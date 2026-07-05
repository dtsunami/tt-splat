#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# proto_intmm_backward_grid — MULTI-TILE int-matmul fused backward on a GXxGY core grid.
#
# The live Stage-4 path (server/fused_backward.py fused_backward_grid) block-shards PX/PY/dLdC/T/S per
# tile and runs the proto_refuse (READER_RF/COMPUTE_RF) kernel per core, each core handling its own tile's
# culled Gaussians. This proto proves the int-matmul variant across a grid: same modified backward
# (exponent LOADED from cb3, from the direction-B affine matmul) but block-sharded to GXxGY cores, each
# with its OWN per-tile Gaussians on GLOBAL pixel coords. Verifies per-tile grads vs a host multi-tile
# golden. Once green, the same swap (READER_RF->READER_IM, COMPUTE_RF->COMPUTE_IM, + block-sharded exponent
# shard) drops into fused_backward_grid behind TT_INTMM_BACKWARD.
#   python scratchpad/proto_intmm_backward_grid.py [GX] [GY] [K]

import sys, os
from pathlib import Path
import numpy as np, torch, ttnn
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scratchpad.proto_intmm_backward_fused import READER, COMPUTE, WRITER, f2u, affine_exponent_device
from scratchpad.proto_intmm_exp_affine import golden_exponent

TS = 32


def _block(dev, grid, totH, totW, shard_h, data=None):
    sh = ttnn.ShardSpec(grid, [shard_h, TS], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, sh)
    if data is None:
        return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, totH, totW]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mc)
    return ttnn.from_torch(data.reshape(1, 1, totH, totW).float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                           device=dev, memory_config=mc)


def tile_scene(gx, gy, K, seed):
    """K Gaussians for tile (gx,gy) with GLOBAL centers inside its 32x32 region; conics ~ sfpu_raster."""
    import math
    ox, oy = gx * TS, gy * TS
    g = torch.Generator().manual_seed(seed)
    cx = ox + 4 + torch.rand(K, generator=g) * 24; cy = oy + 4 + torch.rand(K, generator=g) * 24
    s1 = 3 + torch.rand(K, generator=g) * 4; s2 = 3 + torch.rand(K, generator=g) * 4
    th = torch.rand(K, generator=g) * math.pi
    op = 0.4 + torch.rand(K, generator=g) * 0.4; col = 0.3 + torch.rand(K, generator=g) * 0.6
    a = torch.empty(K); b = torch.empty(K); c = torch.empty(K)
    for i in range(K):
        ct, st = math.cos(th[i]), math.sin(th[i]); R = torch.tensor([[ct, -st], [st, ct]])
        M = torch.inverse(R @ torch.diag(torch.tensor([s1[i] ** 2, s2[i] ** 2])) @ R.T)
        a[i], b[i], c[i] = M[0, 0], M[0, 1], M[1, 1]
    return [dict(cx=float(cx[i]), cy=float(cy[i]), a=float(a[i]), b=float(b[i]), c=float(c[i]),
                 op=float(op[i]), col=float(col[i])) for i in range(K)]


def golden_tile(G, ox, oy, dLdC):
    """Host backward for one tile: GLOBAL pixel coords (ox+j, oy+i), Gaussians in reverse (back-to-front)."""
    K = len(G)
    ii, jj = torch.meshgrid(torch.arange(TS), torch.arange(TS), indexing="ij")
    PX, PY = (jj + ox).double(), (ii + oy).double()
    gold = {k: [0.0] * K for k in ["col", "op", "a", "b", "c", "cx", "cy"]}
    S = torch.zeros(TS, TS).double(); Trun = torch.ones(TS, TS).double()
    for g in range(K):
        q = G[g]; dx, dy = PX - q["cx"], PY - q["cy"]
        gexp = torch.exp(-0.5 * (q["a"] * dx * dx + 2 * q["b"] * dx * dy + q["c"] * dy * dy)); alpha = q["op"] * gexp
        rec = 1 / (1 - alpha); Ti = Trun * rec; w = Ti * alpha
        dCda = Ti * q["col"] - S * rec; dLda = dLdC.double() * dCda; base = dLda * alpha * (-0.5)
        gold["col"][g] = float((dLdC.double() * w).sum()); gold["op"][g] = float((dLda * gexp).sum())
        gold["a"][g] = float((base * dx * dx).sum()); gold["b"][g] = float((base * 2 * dx * dy).sum())
        gold["c"][g] = float((base * dy * dy).sum())
        gold["cx"][g] = float((base * (-2) * (q["a"] * dx + q["b"] * dy)).sum())
        gold["cy"][g] = float((base * (-2) * (q["b"] * dx + q["c"] * dy)).sum())
        S = S + w * q["col"]; Trun = Ti
    return gold


def tile_exponent(dev, G, ox, oy, mode):
    """Exponent [K,32,32] for a tile — Gaussian centers made tile-LOCAL (cx-ox) so dx matches; identical value."""
    K = len(G)
    gxl = torch.tensor([q["cx"] - ox for q in G]); gyl = torch.tensor([q["cy"] - oy for q in G])
    a = torch.tensor([q["a"] for q in G]); b = torch.tensor([q["b"] for q in G]); c = torch.tensor([q["c"] for q in G])
    if mode == "exact":
        return golden_exponent(gxl, gyl, a, b, c)
    return affine_exponent_device(dev, gxl, gyl, a, b, c, K)


def main():
    GX = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    GY = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    K = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    mode = sys.argv[4] if len(sys.argv) > 4 else "intmm"
    Wp, Hp = GX * TS, GY * TS
    NB = TS * TS * 4

    dev = ttnn.open_device(device_id=0)
    try:
        scenes = {(gx, gy): tile_scene(gx, gy, K, seed=100 + gy * GX + gx) for gx in range(GX) for gy in range(GY)}
        dLdC = {(gx, gy): torch.rand(TS, TS, generator=torch.Generator().manual_seed(gy * GX + gx))
                for gx in range(GX) for gy in range(GY)}
        gold = {t: golden_tile(scenes[t], t[0] * TS, t[1] * TS, dLdC[t]) for t in scenes}

        # per-tile exponent -> block-sharded [GY*K*TS, GX*TS], core (gx,gy) shard = its K exponent tiles
        exp_host = torch.zeros(GY * K * TS, GX * TS)
        dl_host = torch.zeros(GY * TS, GX * TS)
        for (gx, gy), G in scenes.items():
            E = tile_exponent(dev, G, gx * TS, gy * TS, mode)                   # [K,32,32]
            exp_host[gy * K * TS:(gy + 1) * K * TS, gx * TS:(gx + 1) * TS] = E.reshape(K * TS, TS)
            dl_host[gy * TS:(gy + 1) * TS, gx * TS:(gx + 1) * TS] = dLdC[(gx, gy)]

        grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GX - 1, GY - 1))])
        ii, jj = torch.meshgrid(torch.arange(Hp), torch.arange(Wp), indexing="ij")
        PXt = _block(dev, grid, GY * TS, Wp, TS, jj.float()); PYt = _block(dev, grid, GY * TS, Wp, TS, ii.float())
        dLt = _block(dev, grid, GY * TS, Wp, TS, dl_host)
        Tt = _block(dev, grid, GY * TS, Wp, TS, torch.ones(GY * TS, Wp))
        St = _block(dev, grid, GY * TS, Wp, TS, torch.zeros(GY * TS, Wp))
        ones_t = _block(dev, grid, GY * TS, Wp, TS, torch.ones(GY * TS, Wp))
        ext = _block(dev, grid, GY * K * TS, Wp, K * TS, exp_host)              # exponent shard
        Sout = _block(dev, grid, GY * TS, Wp, TS); Tout = _block(dev, grid, GY * TS, Wp, TS)
        outs = [_block(dev, grid, GY * K * TS, Wp, K * TS) for _ in range(7)]

        coords = {(gx, gy): (lambda hp: (hp.x, hp.y))(dev.worker_core_from_logical_core(ttnn.CoreCoord(gx, gy)))
                  for gx in range(GX) for gy in range(GY)}
        cbf = lambda i, d: ttnn.CBDescriptor(total_size=d * NB, core_ranges=grid,
                 format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=NB)])
        ks = lambda s, rt, cfg, cta=[]: ttnn.KernelDescriptor(
            kernel_source=s, source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=grid, runtime_args=rt, compile_time_args=cta, config=cfg)

        rt_r, rt_c, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        oaddr = [o.buffer_address() for o in outs]
        for gx in range(GX):
            for gy in range(GY):
                sx, sy = coords[(gx, gy)]
                G = scenes[(gx, gy)]
                cargs = []
                for q in G:
                    cargs += [f2u(q["cx"]), f2u(q["cy"]), f2u(q["a"]), f2u(2 * q["b"]), f2u(q["c"]),
                              f2u(q["op"]), f2u(q["col"]), f2u(q["b"])]
                rt_c[gx][gy] = cargs
                rt_r[gx][gy] = [sx, sy, PXt.buffer_address(), PYt.buffer_address(), dLt.buffer_address(),
                                Tt.buffer_address(), St.buffer_address(), NB, K, ones_t.buffer_address(),
                                Sout.buffer_address(), Tout.buffer_address(), ext.buffer_address()]
                rt_w[gx][gy] = [sx, sy, K, NB] + oaddr
        cbs = ([cbf(i, 2) for i in (0, 1, 2, 5, 6, 24, 25, 26, 27)] + [cbf(3, K)]
               + [cbf(i, 2) for i in (8, 9, 10, 11, 12, 13, 14)]
               + [cbf(i, 3) for i in (16, 17, 18, 19, 20, 21, 22)])
        prog = ttnn.ProgramDescriptor(kernels=[
            ks(READER, rt_r, ttnn.ReaderConfigDescriptor()),
            ks(COMPUTE, rt_c, ttnn.ComputeConfigDescriptor(), [K]),
            ks(WRITER, rt_w, ttnn.WriterConfigDescriptor())], semaphores=[], cbs=cbs)
        ttnn.generic_op([PXt, outs[0]], prog)

        names = ["col", "op", "a", "c", "b", "cx", "cy"]
        allg = [gold[t][k][g] for t in gold for k in gold[t] for g in range(K)]
        scale = max(abs(v) for v in allg)
        got = [ttnn.to_torch(outs[i]).reshape(GY, K, TS, GX, TS) for i in range(7)]
        worst, ww = 0.0, ""
        for gx in range(GX):
            for gy in range(GY):
                for i, n in enumerate(names):
                    for g in range(K):
                        dev_val = float(got[i][gy, g, 0, gx, 0])
                        e = abs(dev_val - gold[(gx, gy)][n][g]) / scale
                        if e > worst: worst, ww = e, f"tile({gx},{gy}).{n}[{g}]"
        tag = "OK " if worst < 2e-2 else "FAIL"
        print(f"[{tag}] MULTI-TILE grid {GX}x{GY} K={K} mode={mode}  worst_err/scale={worst:.2e} @{ww}  (gate 2e-2)")
        print("GRID_OK" if worst < 2e-2 else "GRID_FAIL")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
