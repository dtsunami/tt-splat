#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Phase 2b: reusable single-tile (32x32) FUSED BACKWARD — one generic_op kernel computes all 7 grads
for K Gaussians (reverse-blend, recip-reconstruct-T, suffix-S via CB recurrence). Verified vs torch
(K=2/K=4, err/scale 8e-3). Drop-in replacement for the O(N) ttnn-op backward in device_raster, at H=W=32.

  grads = fused_backward(dev, params_rev, dLdC, Tfinal)
    params_rev : list of K dicts {cx,cy,a,b,c,op,col} in REVERSE depth order (back-to-front)
    dLdC       : torch [32,32] upstream dL/dC for this channel
    Tfinal     : torch [32,32] final transmittance from the forward
    -> dict {cx,cy,a,b,c,op,col: np.ndarray[K]}  (same reverse order as params_rev)

Full kernel + verification: docs/pathclear/m17_fused_backward.py.
"""
from __future__ import annotations
import os
import struct
import numpy as np
import torch
import ttnn

try:                                                    # int-matmul backward gate (default sfpu if unavailable)
    from kernel_registry import active as _kp_active
except Exception:
    def _kp_active(_site): return "sfpu"

HOME = (1, 1)
TS = 32
FUSED_K = 16                          # fixed compile-time K (pad chunks with no-op dummies) -> 1 JIT compile
# Cap the per-core drain-once accumulator (S3/S4) at _MAXNB chunk-tiles. out_acc holds nbatch =
# ceil(densest_tile_gaussians / FUSED_K) tiles/core; after heavy densification one tile can hold thousands of
# Gaussians, overflowing worker L1 into the static circular-buffer region (the program-N CB/L1 clash TT_THROW).
# Drain in <=_MAXNB-chunk windows -> bounded L1; the S/T recurrence threads across windows -> bit-identical.
_MAXNB = max(1, int(os.environ.get("TT_FB_MAXNB", "64")))
_DUMMY_G = {"cx": 0.0, "cy": 0.0, "a": 1.0, "b": 0.0, "c": 1.0, "op": 0.0, "col": 0.0}   # op=0 -> no contribution


def f2u(x): return struct.unpack("<I", struct.pack("<f", float(x)))[0]

# kernels (verbatim from the verified m17 K-loop kernel)
from pathlib import Path as _P
_m17 = (_P(__file__).resolve().parent.parent / "docs" / "pathclear" / "m17_fused_backward.py").read_text()
_g = {}
exec(compile(_m17, "m17", "exec"), _g)          # pulls in READER, COMPUTE, WRITER strings + f2u
READER, COMPUTE, WRITER = _g["READER"], _g["COMPUTE"], _g["WRITER"]

_NAMES = ["col", "op", "a", "c", "b", "cx", "cy"]   # CB pack order 16..22

# ============================================================================================
# STAGE 2 — on-device per-tile reduce via a SEPARATE fp32 reduce dispatch (gate FB_S2=1). A fused
# single-kernel reduce was tried but can't reach the precision needed (a/c grads are signed dx^2/dy^2
# sums; bf16 dst -> rel 1.0), and enforce_fp32_accumulation
# requires global fp32_dest_acc_en, which halves dst 16->8 and breaks m17's 16-slot arithmetic. So:
#   dispatch-1 = m17 (writes 7 full-tile products to L1, unchanged)
#   dispatch-2 = these RED kernels (fp32_dest_acc_en=True): stream each L1 product tile -> fp32 reduce ->
#                scalar -> ONE packed output tile/core at [g,j]. Products never round-trip host.
# ============================================================================================
READER_RED = r"""
#include "dataflow_api.h"
void kernel_main() {
    uint32_t sx=get_arg_val<uint32_t>(0), sy=get_arg_val<uint32_t>(1), nb=get_arg_val<uint32_t>(2), K=get_arg_val<uint32_t>(3);
    cb_reserve_back(23,1);
    volatile tt_l1_ptr uint32_t* sp=(volatile tt_l1_ptr uint32_t*)get_write_ptr(23);
    for (uint32_t k=0;k<1024;k++) sp[k]=0;
    for (uint32_t f=0;f<4;f++) for (uint32_t k=0;k<16;k++) sp[f*256+k]=0x3F800000u;
    cb_push_back(23,1);
    for (uint32_t g=0; g<K; g++)
        for (uint32_t j=0; j<7; j++) {
            uint32_t base=get_arg_val<uint32_t>(4+j);           // out_j per-core shard base
            cb_reserve_back(0,1);
            noc_async_read(get_noc_addr(sx,sy, base + g*nb), get_write_ptr(0), nb);
            noc_async_read_barrier();
            cb_push_back(0,1);
        }
}
"""

COMPUTE_RED = r"""
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reduce.h"
void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    cb_wait_front(23,1);
    compute_kernel_hw_startup(0, 23, 16);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR, true>(0, 23, 16);
    for (uint32_t i=0; i<7*K; i++) {
        cb_wait_front(0,1); cb_reserve_back(16,1);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR, true>(0, 23, 0, 0, 0);
        tile_regs_commit(); tile_regs_wait();
        pack_tile(0,16);
        tile_regs_release();
        cb_push_back(16,1); cb_pop_front(0,1);
    }
    reduce_uninit<true>();
}
"""

WRITER_RED = r"""
#include "dataflow_api.h"
void kernel_main() {
    uint32_t sx=get_arg_val<uint32_t>(0), sy=get_arg_val<uint32_t>(1), nb=get_arg_val<uint32_t>(2), K=get_arg_val<uint32_t>(3);
    uint32_t base=get_arg_val<uint32_t>(4);   // output base; scalar -> logical [g, j*4] (16B-aligned)
    uint32_t toff=get_arg_val<uint32_t>(5);   // float offset of this chunk's tile in the accumulator (S3); 0 for S2
    for (uint32_t g=0; g<K; g++)              // 4-byte noc writes MUST be 16B-aligned (col stride 4 floats)
        for (uint32_t j=0; j<7; j++) {
            uint32_t col = j*4;                                   // logical column (0,4,8,...,24)
            uint32_t face = (col < 16) ? 0u : 1u;                 // tile face0=cols0-15, face1=cols16-31
            uint32_t off  = (toff + face*256u + g*16u + (col - face*16u)) * 4u;   // byte offset
            cb_wait_front(16,1);
            noc_async_write(get_read_ptr(16), get_noc_addr(sx,sy, base + off), 4);
            noc_async_write_barrier();
            cb_pop_front(16,1);
        }
}
"""

# ============================================================================================
# STAGE 4 (gate FB_S4 / stage="s4") — RE-FUSED: the spatial reduce rides the IDLE MATRIX ENGINE inside the
# m17 bf16 arithmetic kernel (the keystone, proto_refuse.py). PHASE A = SFPU arith -> 7 product tiles in
# temp CBs 8..14 (+ S/T 26/27); PHASE B = 2-stage ones-matmul reduce each -> 7 scalars in CBs 16..22.
# ONE dispatch (no separate RED), and NO 7 full-tile `outs` L1 tensors (~448KB/core) -> the L1 footprint
# that capped Gaussian density collapses. WRITER_S4 writes each scalar -> out_acc at [g, j*4] (S3 layout).
# ============================================================================================
from pathlib import Path as _P2
_root2 = _P2(__file__).resolve().parent.parent
_rf_cand = [_root2 / "src" / "prototypes" / "proto_refuse.py",   # post-reorg home
            _root2 / "scratchpad" / "proto_refuse.py"]           # legacy location
_rfp = next((p for p in _rf_cand if p.is_file()), None)
if _rfp is None:
    raise FileNotFoundError("proto_refuse.py (resident fused-backward kernel source) not found in "
                            + " or ".join(str(p.parent) for p in _rf_cand) + " — moved during a reorg? "
                            "Add its new location to _rf_cand in server/fused_backward.py.")
_rf = _rfp.read_text()
_rg = {}
exec(compile(_rf, "proto_refuse", "exec"), _rg)
READER_RF, COMPUTE_RF = _rg["READER"], _rg["COMPUTE"]    # grid-ready (per-core sx,sy); CB5=ones, CB6=colsums

WRITER_S4 = r"""
#include "dataflow_api.h"
void kernel_main() {
    uint32_t sx=get_arg_val<uint32_t>(0), sy=get_arg_val<uint32_t>(1), nb=get_arg_val<uint32_t>(2), K=get_arg_val<uint32_t>(3);
    uint32_t base=get_arg_val<uint32_t>(4), toff=get_arg_val<uint32_t>(5);
    for (uint32_t g=0; g<K; g++)
        for (uint32_t j=0; j<7; j++) {                       // reduced scalar at [0,0] of output CB 16+j
            uint32_t cb = 16+j, col = j*4;
            uint32_t face = (col < 16) ? 0u : 1u;
            uint32_t off  = (toff + face*256u + g*16u + (col - face*16u)) * 4u;
            cb_wait_front(cb,1);
            noc_async_write(get_read_ptr(cb), get_noc_addr(sx,sy, base + off), 4);
            noc_async_write_barrier();
            cb_pop_front(cb,1);
        }
}
"""


# ============================================================================================
# INT-MATMUL BACKWARD (gate TT_INTMM_BACKWARD via kernel_registry) — direction-B affine 3-limb int8
# exponent on the IDLE MATRIX ENGINE feeds the S4 backward. READER_IM streams K exponent tiles into cb3;
# COMPUTE_IM = COMPUTE_RF with ONE change: the exponent (d12) is LOADED from cb3 instead of built from the
# conic (power=a·dx²+2b·dxdy+c·dy²); dx,dy still computed for the 7 grads; exp+grads+recurrence+matmul-reduce
# unchanged. Validated on silicon: proto_intmm_backward_{fused,grid}.py (grads <2e-2, ==exact path).
# ============================================================================================
READER_IM = r"""
#include "dataflow_api.h"
void kernel_main() {
    uint32_t sx=get_arg_val<uint32_t>(0), sy=get_arg_val<uint32_t>(1);
    uint32_t px=get_arg_val<uint32_t>(2), py=get_arg_val<uint32_t>(3), dl=get_arg_val<uint32_t>(4);
    uint32_t tf=get_arg_val<uint32_t>(5), sz=get_arg_val<uint32_t>(6), nb=get_arg_val<uint32_t>(7), K=get_arg_val<uint32_t>(8);
    uint32_t ones=get_arg_val<uint32_t>(9), so=get_arg_val<uint32_t>(10), to=get_arg_val<uint32_t>(11), ex=get_arg_val<uint32_t>(12);
    cb_reserve_back(0,1); noc_async_read(get_noc_addr(sx,sy,px), get_write_ptr(0), nb);
    cb_reserve_back(1,1); noc_async_read(get_noc_addr(sx,sy,py), get_write_ptr(1), nb);
    cb_reserve_back(2,1); noc_async_read(get_noc_addr(sx,sy,dl), get_write_ptr(2), nb);
    cb_reserve_back(24,1); noc_async_read(get_noc_addr(sx,sy,sz), get_write_ptr(24), nb);
    cb_reserve_back(25,1); noc_async_read(get_noc_addr(sx,sy,tf), get_write_ptr(25), nb);
    cb_reserve_back(5,1);  noc_async_read(get_noc_addr(sx,sy,ones), get_write_ptr(5), nb);
    noc_async_read_barrier();
    cb_push_back(0,1); cb_push_back(1,1); cb_push_back(2,1); cb_push_back(24,1); cb_push_back(25,1); cb_push_back(5,1);
    for (uint32_t g=0; g<K; g++) {
        cb_reserve_back(3,1); noc_async_read(get_noc_addr(sx,sy,ex + g*nb), get_write_ptr(3), nb);
        noc_async_read_barrier(); cb_push_back(3,1);
    }
    for (uint32_t g=1; g<K; g++) {
        cb_wait_front(26,1); cb_wait_front(27,1);
        cb_reserve_back(24,1); noc_async_read(get_noc_addr(sx,sy,get_read_ptr(26)), get_write_ptr(24), nb);
        cb_reserve_back(25,1); noc_async_read(get_noc_addr(sx,sy,get_read_ptr(27)), get_write_ptr(25), nb);
        noc_async_read_barrier();
        cb_push_back(24,1); cb_push_back(25,1);
        cb_pop_front(26,1); cb_pop_front(27,1);
    }
    cb_wait_front(26,1); cb_wait_front(27,1);
    noc_async_write(get_read_ptr(26), get_noc_addr(sx,sy,so), nb);
    noc_async_write(get_read_ptr(27), get_noc_addr(sx,sy,to), nb);
    noc_async_write_barrier();
    cb_pop_front(26,1); cb_pop_front(27,1);
}
"""

# COMPUTE_IM derived from the proven COMPUTE_RF by swapping ONLY the power-from-conic block for a cb3 load.
_POWER_RF = """        mul_binary_tile(0,0,12); mul_unary_tile(12,a);
        mul_binary_tile(1,1,13); mul_unary_tile(13,c); add_binary_tile(12,13,12);
        mul_binary_tile(0,1,13); mul_unary_tile(13,twob); add_binary_tile(12,13,12);
        mul_unary_tile(12,NHALF); exp_tile(12);"""
_EXP_IM = """        copy_tile_init(3); copy_tile(3,0,12);                         // d12 = exponent (int-matmul, already -½|v|²)
        exp_tile(12);"""
assert _POWER_RF in COMPUTE_RF, "COMPUTE_RF power block moved — update COMPUTE_IM derivation"
COMPUTE_IM = (COMPUTE_RF
              .replace("cb_wait_front(24,1); cb_wait_front(25,1);",
                       "cb_wait_front(24,1); cb_wait_front(25,1); cb_wait_front(3,1);", 1)
              .replace(_POWER_RF, _EXP_IM, 1)
              .replace("cb_pop_front(24,1); cb_pop_front(25,1);",
                       "cb_pop_front(3,1); cb_pop_front(24,1); cb_pop_front(25,1);", 1))


def _affine_exp(dev, gxl, gyl, a, b, c, M, nl=3):
    """Direction-B affine nl-limb int-matmul -> exponent [M,32,32] for M Gaussians (tile-LOCAL centers, so
    dx matches the kernel's global-coord dx). v=A@B: A=[1,i] const; B=per-gaussian affine coeffs split into
    nl int8 limbs (bf16-exact); (Σ 128^l·(A@limb_l))·s reconstructs v, exponent=-½|v|². fp32 matmul output."""
    sa = a.clamp(min=1e-8).sqrt(); m12 = b / sa; m22 = (c - b * b / a).clamp(min=0).sqrt()
    off1 = -(sa * gxl + m12 * gyl); off2 = -(m22 * gyl)
    A = torch.zeros(TS, TS, dtype=torch.double); A[:, 0] = 1.0; A[:, 1] = torch.arange(TS).double()
    j = torch.arange(TS).double()
    B1 = torch.zeros(TS, TS * M, dtype=torch.double); B2 = torch.zeros(TS, TS * M, dtype=torch.double)
    for g in range(M):
        sl = slice(g * TS, (g + 1) * TS)
        B1[0, sl] = sa[g] * j + off1[g]; B1[1, sl] = m12[g]
        B2[0, sl] = off2[g]; B2[1, sl] = m22[g]

    def limbs(B):
        s = torch.zeros(M, dtype=torch.double); L = [torch.zeros(TS, TS * M, dtype=torch.double) for _ in range(nl)]
        span = float(128 ** (nl - 1) * 127)
        for g in range(M):
            sl = slice(g * TS, (g + 1) * TS); blk = B[:, sl]
            sg = blk.abs().max().clamp(min=1e-12) / span; s[g] = sg
            q = torch.round(blk / sg); rem = q
            for l in range(nl - 1, -1, -1):
                base = 128 ** l; d = torch.round(rem / base) if l > 0 else rem; L[l][:, sl] = d; rem = rem - d * base
        return L, s
    L1, s1 = limbs(B1); L2, s2 = limbs(B2)
    cfg = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 math_approx_mode=False, fp32_dest_acc_en=True)
    def T(t, W): return ttnn.from_torch(t.reshape(1, 1, TS, W), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    tA = T(A, TS)
    mm = lambda y: ttnn.to_torch(ttnn.matmul(tA, y, compute_kernel_config=cfg, dtype=ttnn.float32)).reshape(TS, TS * M)
    E1 = [mm(T(L1[l], TS * M)) for l in range(nl)]; E2 = [mm(T(L2[l], TS * M)) for l in range(nl)]
    E = torch.empty(M, TS, TS, dtype=torch.double)
    for g in range(M):
        sl = slice(g * TS, (g + 1) * TS)
        V1 = sum((128.0 ** l) * E1[l][:, sl].double() for l in range(nl)) * float(s1[g])
        V2 = sum((128.0 ** l) * E2[l][:, sl].double() for l in range(nl)) * float(s2[g])
        E[g] = -0.5 * (V1 * V1 + V2 * V2)
    return E


def _block(dev, grid, totH, totW, shard_h, data=None):
    sh = ttnn.ShardSpec(grid, [shard_h, TS], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, sh)
    if data is None:
        return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, totH, totW]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mc)
    return ttnn.from_torch(data.reshape(1, 1, totH, totW).float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                           device=dev, memory_config=mc)


def fused_backward_grid(dev, cxv, cyv, av, bv, cv, opv, colv, tile_lists, ntx, nty, Wp, Hp, gi, Tfin, stage=None):
    """STAGE A — grid-sharded backward: ONE dispatch per (chunk, channel), all tiles parallel (vs the
    host-tile-loop). Block-shard PX/PY/dLdC/T/S per tile; each core runs the m17 kernel on its tile's
    chunk of <=FUSED_K Gaussians; S/T threaded across chunks as on-device block-sharded tensors. Products
    drain per chunk -> host accumulate. Returns geomg{}, colg[3] over the valid Gaussian indexing."""
    GX, GY = ntx, nty
    N = cxv.shape[0]
    import numpy as np, os as _os, time as _time
    geomg = {k: np.zeros(N) for k in ("cx", "cy", "a", "b", "c", "op")}
    colg = [np.zeros(N) for _ in range(3)]
    maxc = max((len(l) for l in tile_lists), default=0)
    if maxc == 0:
        return geomg, colg
    nbatch = (maxc + FUSED_K - 1) // FUSED_K

    _PROF = _os.environ.get("FB_PROF", "0") == "1"
    if stage is None:                              # no explicit caller stage -> env (default = baseline host reduce)
        _S4 = _os.environ.get("FB_S4", "0") == "1"     # Stage 4: RE-FUSED matmul reduce, ONE dispatch, no `outs`
        _S3 = _os.environ.get("FB_S3", "0") == "1" and not _S4   # Stage 3: on-device accumulate, drain once/channel
        _S2 = _os.environ.get("FB_S2", "0") == "1" and not _S3 and not _S4   # Stage 2: in-kernel reduce
    else:                                          # explicit override ("s4"/"s3"/"s2"/"base"); training defaults "s3"
        _S4 = stage == "s4"; _S3 = stage == "s3"; _S2 = stage == "s2"
    _IM = _kp_active("backward") == "intmm"        # TT_INTMM_BACKWARD: affine int-matmul exponent feeds S4
    if _IM:                                         # int-matmul rides the S4 re-fused matmul reduce
        _S4 = True; _S3 = False; _S2 = False
    _red = _S2 or _S3                              # S2/S3 need the SEPARATE fp32 reduce dispatch; S4 fuses it in
    _drain = _S3 or _S4                            # S3 and S4 accumulate on-device, drain once per pass

    # ---- CHANNEL PARALLELISM: stack R/G/B onto 3 vertical core-bands (logical y = band*GY + gy) so all
    #      3 channels run in ONE dispatch set instead of 3 serial passes. Geometry (cx,cy,a,b,c,op) is
    #      channel-invariant; only dLdC and `col` differ per band -> ~3x fewer dispatches over ~3x cores.
    #      Falls back to the serial 3-pass path (NBND=1) when the band-grid exceeds the worker grid. ----
    CH = 3
    _CHP = _os.environ.get("FB_CHANPAR", "1") == "1"
    try:
        _gs = dev.compute_with_storage_grid_size(); _maxX, _maxY = _gs.x, _gs.y
    except Exception:
        _maxX = _maxY = 0
    if _CHP and _maxY and GX <= _maxX and GY * CH <= _maxY:
        NBND = CH                                  # channels parallel across bands (band b -> channel b)
    else:
        NBND = 1                                   # serial fallback: one band, 3 passes
        if _CHP and _PROF:
            print(f"      [fb_grid] channel-parallel OFF (need {GX}x{GY*CH}, grid {_maxX}x{_maxY}); serial", flush=True)
    GYx = GY * NBND
    passes = [None] if NBND == CH else [0, 1, 2]   # None = single parallel pass; else serial channel index
    def _chan(b, p):                               # color channel that band b carries on pass p
        return b if NBND == CH else p

    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GX - 1, GYx - 1))])
    ii, jj = torch.meshgrid(torch.arange(Hp), torch.arange(Wp), indexing="ij")
    PXt = _block(dev, grid, GYx * TS, Wp, TS, torch.cat([jj] * NBND, dim=0).float())   # pixel coords replicated per band
    PYt = _block(dev, grid, GYx * TS, Wp, TS, torch.cat([ii] * NBND, dim=0).float())
    coords = {(gx, gy): (lambda hp: (hp.x, hp.y))(dev.worker_core_from_logical_core(ttnn.CoreCoord(gx, gy)))
              for gx in range(GX) for gy in range(GYx)}
    NB = TS * TS * 4
    SHF = FUSED_K * TS                                                  # output shard height (FUSED_K tiles)
    cbf = lambda i, d: ttnn.CBDescriptor(total_size=d * NB, core_ranges=grid,
             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=NB)])
    ks = lambda s, rt, cfg, cta=[]: ttnn.KernelDescriptor(
        kernel_source=s, source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=grid, runtime_args=rt, compile_time_args=cta, config=cfg)

    def tile_chunk(t, c):    # tile t's Gaussians [c*K:(c+1)*K] padded to FUSED_K, in REVERSE order
        lst = tile_lists[t][::-1][c * FUSED_K:(c + 1) * FUSED_K]
        return lst, lst + [None] * (FUSED_K - len(lst))

    _tac = {"alloc": 0.0, "args": 0.0, "prog": 0.0, "disp": 0.0, "readback": 0.0, "accum": 0.0}
    def _now(): return _time.perf_counter()
    # ---- STAGE 1: precompute channel-INVARIANT geometry args ONCE; patch only `col` per channel ----
    _t = _now()
    _DC = [f2u(_DUMMY_G["cx"]), f2u(_DUMMY_G["cy"]), f2u(_DUMMY_G["a"]), f2u(2 * _DUMMY_G["b"]),
           f2u(_DUMMY_G["c"]), f2u(_DUMMY_G["op"]), f2u(_DUMMY_G["col"]), f2u(_DUMMY_G["b"])]   # cached dummy block
    geo_args = {}                                       # (c,gx,gy) -> (cargs[8*FUSED_K], real [(slot,gid)])
    for c in range(nbatch):
        for gx in range(GX):
            for gy in range(GY):
                _, padded = tile_chunk(gy * ntx + gx, c)
                cargs = []; real = []
                for si, i in enumerate(padded):
                    if i is None:
                        cargs += _DC
                    else:
                        cargs += [f2u(cxv[i]), f2u(cyv[i]), f2u(av[i]), f2u(2 * bv[i]), f2u(cv[i]),
                                  f2u(opv[i]), 0, f2u(bv[i])]    # col (idx 6) patched per channel below
                        real.append((si, i))
                geo_args[(c, gx, gy)] = (cargs, real)
    if _S4:                                          # RE-FUSED: NO 7 full-tile product tensors (~448KB/core saved);
        ones_t = _block(dev, grid, GYx * TS, GX * TS, TS, torch.ones(GYx * TS, GX * TS))   # matmul-reduce ones
        # out_acc (drain-once accumulator) allocated per drain-window inside the pass loop (L1 cap, see _MAXNB)
    else:
        outs = [_block(dev, grid, GYx * SHF, Wp, SHF) for _ in range(7)]   # dispatch-1 (m17) products in L1
        out_addrs = [o.buffer_address() for o in outs]
        if _S2:                                      # per-chunk compact output: ONE tile/core, scalar at [g, j*4]
            out_s2 = _block(dev, grid, GYx * TS, GX * TS, TS)
        # _S3 out_acc allocated per drain-window inside the pass loop (L1 cap, see _MAXNB)
    _tac["args"] += _now() - _t

    for p in passes:
        # per-band stacked dLdC / Tfinal / S: band b holds channel _chan(b,p) (Tfinal is geometry-only -> replicated)
        dl_stack = np.concatenate([gi[:, :, _chan(b, p)] for b in range(NBND)], axis=0)
        dLt = _block(dev, grid, GYx * TS, Wp, TS, torch.from_numpy(dl_stack.copy()))
        Tt = _block(dev, grid, GYx * TS, Wp, TS, torch.from_numpy(np.tile(Tfin, (NBND, 1)).copy()))
        St = _block(dev, grid, GYx * TS, Wp, TS, torch.zeros(GYx * TS, Wp))
        for g0 in range(0, nbatch, _MAXNB):               # drain in <=_MAXNB-chunk windows (L1 cap, see _MAXNB)
            grp = min(_MAXNB, nbatch - g0)
            if _drain:                                    # per-window accumulator: chunk j -> tile j
                out_acc = _block(dev, grid, GYx * grp * TS, GX * TS, grp * TS)
            for j in range(grp):
                c = g0 + j
                _t = _now()
                ext = None
                if _IM:               # affine int-matmul exponent for THIS chunk (geometry=channel-invariant -> replicate over bands)
                    M = GX * GY * FUSED_K
                    gxa = np.zeros(M); gya = np.zeros(M); aa = np.ones(M); ba = np.zeros(M); ca = np.ones(M)
                    for gx in range(GX):
                        for gy in range(GY):
                            _, padded = tile_chunk(gy * ntx + gx, c)
                            ox, oy = gx * TS, gy * TS
                            for si, i in enumerate(padded):
                                if i is not None:
                                    idx = (gy * GX + gx) * FUSED_K + si
                                    gxa[idx] = cxv[i] - ox; gya[idx] = cyv[i] - oy
                                    aa[idx] = av[i]; ba[idx] = bv[i]; ca[idx] = cv[i]
                    E = _affine_exp(dev, torch.from_numpy(gxa), torch.from_numpy(gya),
                                    torch.from_numpy(aa), torch.from_numpy(ba), torch.from_numpy(ca), M
                                    ).reshape(GY, GX, FUSED_K, TS, TS)
                    exp_host = torch.zeros(GYx * FUSED_K * TS, GX * TS)
                    for bnd in range(NBND):
                        for gy in range(GY):
                            for gx in range(GX):
                                lyv = bnd * GY + gy
                                exp_host[lyv * FUSED_K * TS:(lyv + 1) * FUSED_K * TS, gx * TS:(gx + 1) * TS] = \
                                    E[gy, gx].reshape(FUSED_K * TS, TS)
                    ext = _block(dev, grid, GYx * FUSED_K * TS, GX * TS, FUSED_K * TS, exp_host)
                Sout = _block(dev, grid, GYx * TS, Wp, TS)
                Tout = _block(dev, grid, GYx * TS, Wp, TS)
                _tac["alloc"] += _now() - _t; _t = _now()
                rt_r, rt_c, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                toff = j * (TS * TS)                          # this chunk's tile in the window accumulator
                for gx in range(GX):
                    for gy in range(GY):
                        cargs, real = geo_args[(c, gx, gy)]
                        for b in range(NBND):
                            ly = b * GY + gy                  # logical core row for this band
                            sx, sy = coords[(gx, ly)]
                            ch = _chan(b, p)
                            cc = cargs[:]                     # copy; patch only the per-channel col words
                            for (si, i) in real:
                                cc[si * 8 + 6] = f2u(colv[ch][i])
                            rt_c[gx][ly] = cc
                            if _S4:                           # re-fused: ones at arg 9; writer -> out_acc scalars
                                rt_r[gx][ly] = [sx, sy, PXt.buffer_address(), PYt.buffer_address(), dLt.buffer_address(),
                                                Tt.buffer_address(), St.buffer_address(), NB, FUSED_K,
                                                ones_t.buffer_address(), Sout.buffer_address(), Tout.buffer_address()] \
                                               + ([ext.buffer_address()] if _IM else [])   # exponent shard (arg 12)
                                rt_w[gx][ly] = [sx, sy, NB, FUSED_K, out_acc.buffer_address(), toff]
                            else:
                                rt_r[gx][ly] = [sx, sy, PXt.buffer_address(), PYt.buffer_address(), dLt.buffer_address(),
                                                Tt.buffer_address(), St.buffer_address(), NB, FUSED_K,
                                                Sout.buffer_address(), Tout.buffer_address()]
                                rt_w[gx][ly] = [sx, sy, FUSED_K, NB] + out_addrs
                _tac["args"] += _now() - _t; _t = _now()
                if _S4:                                       # ONE dispatch: SFPU arith + matmul reduce -> scalars
                    prog = ttnn.ProgramDescriptor(kernels=[    # _IM: int-matmul exponent (cb3) instead of conic
                        ks(READER_IM if _IM else READER_RF, rt_r, ttnn.ReaderConfigDescriptor()),
                        ks(COMPUTE_IM if _IM else COMPUTE_RF, rt_c, ttnn.ComputeConfigDescriptor(), [FUSED_K]),
                        ks(WRITER_S4, rt_w, ttnn.WriterConfigDescriptor())],
                        semaphores=[], cbs=[cbf(i, 2) for i in (0, 1, 2, 5, 6, 24, 25, 26, 27)]
                                           + [cbf(i, 2) for i in range(8, 15)] + [cbf(i, 3) for i in range(16, 23)]
                                           + ([cbf(3, FUSED_K)] if _IM else []))
                    _tac["prog"] += _now() - _t; _t = _now()
                    ttnn.generic_op([PXt, out_acc], prog)
                else:
                    prog = ttnn.ProgramDescriptor(kernels=[   # dispatch-1: m17 -> 7 full-tile products in L1
                        ks(READER, rt_r, ttnn.ReaderConfigDescriptor()),
                        ks(COMPUTE, rt_c, ttnn.ComputeConfigDescriptor(), [FUSED_K]),
                        ks(WRITER, rt_w, ttnn.WriterConfigDescriptor())],
                        semaphores=[], cbs=[cbf(i, 2) for i in (0, 1, 2, 24, 25, 26, 27)] + [cbf(i, 3) for i in range(16, 23)])
                    _tac["prog"] += _now() - _t; _t = _now()
                    ttnn.generic_op([PXt, outs[0]], prog)
                if _red:                                      # dispatch-2: fp32 reduce each L1 product tile -> scalar
                    out_t = out_acc if _S3 else out_s2
                    toff = j * (TS * TS) if _S3 else 0         # chunk j -> its own tile in the window accumulator
                    rr, rc, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                    for gx in range(GX):
                        for ly in range(GYx):
                            sx, sy = coords[(gx, ly)]
                            rr[gx][ly] = [sx, sy, NB, FUSED_K] + out_addrs
                            rc[gx][ly] = []
                            rw[gx][ly] = [sx, sy, NB, FUSED_K, out_t.buffer_address(), toff]
                    cfg32 = ttnn.ComputeConfigDescriptor(); cfg32.fp32_dest_acc_en = True
                    prog2 = ttnn.ProgramDescriptor(kernels=[
                        ks(READER_RED, rr, ttnn.ReaderConfigDescriptor()),
                        ks(COMPUTE_RED, rc, cfg32, [FUSED_K]),
                        ks(WRITER_RED, rw, ttnn.WriterConfigDescriptor())],
                        semaphores=[], cbs=[cbf(0, 4), cbf(16, 4), cbf(23, 1)])
                    ttnn.generic_op([outs[0], out_t], prog2)
                    if _S2 and _os.environ.get("FB_DBG", "0") == "1" and p in (0, None) and c == 0:
                        dbg = ttnn.to_torch(out_s2).reshape(GYx, TS, GX, TS)
                        for jo, o in enumerate(outs):
                            ref_full = ttnn.to_torch(o).reshape(GYx, FUSED_K, TS, GX, TS).sum(dim=(2, 4))
                            dev_red = dbg[:, :FUSED_K, :, jo * 4]
                            e = (dev_red - ref_full).abs().max().item(); s = ref_full.abs().max().item() + 1e-9
                            print(f"   DBG out[{jo}]={_NAMES[jo]:3}: dev-reduce vs host-sum-of-same-products "
                                  f"max_abs={e:.3e} rel={e/s:.3e}", flush=True)
                _tac["disp"] += _now() - _t; _t = _now()
                if not _drain:                                # S2 / baseline: readback + accumulate PER CHUNK
                    if _S2:    # ONE small readback; fp32-reduced scalar at logical [g, jo*4] (16B-aligned writes)
                        tt = ttnn.to_torch(out_s2).reshape(GYx, TS, GX, TS)
                        hs = [tt[:, :FUSED_K, :, jo * 4].numpy() for jo in range(7)]
                    else:
                        # reduce each [GYx*FK*TS, GX*TS] output to per-(band-row, slot, tile-col) scalars in ONE torch op
                        hs = [ttnn.to_torch(o).reshape(GYx, FUSED_K, TS, GX, TS).sum(dim=(2, 4)).numpy() for o in outs]
                    _tac["readback"] += _now() - _t; _t = _now()
                    for gx in range(GX):                      # vectorized over slots (no per-element float())
                        for gy in range(GY):
                            lst, _ = tile_chunk(gy * ntx + gx, c)
                            if not lst:
                                continue
                            idx = np.asarray(lst); L = idx.shape[0]
                            for b in range(NBND):
                                yy = b * GY + gy; ch = _chan(b, p)
                                for gi_i, name in enumerate(_NAMES):
                                    vals = hs[gi_i][yy, :L, gx]
                                    (colg[ch] if name == "col" else geomg[name])[idx] += vals
                    _tac["accum"] += _now() - _t
                St, Tt = Sout, Tout
            if _drain:                                        # Stage 3/4: drain THIS window's accumulator
                _t = _now()
                tt = ttnn.to_torch(out_acc).reshape(GYx, grp, TS, GX, TS)   # [band-row, chunk, row, gx, col]
                _tac["readback"] += _now() - _t; _t = _now()
                base = g0 * FUSED_K                            # reversed-gid offset of this window
                for gx in range(GX):
                    for gy in range(GY):
                        rev = tile_lists[gy * ntx + gx][::-1]
                        L = len(rev)
                        if L <= base:                         # tile fully drained by prior windows
                            continue
                        idx = np.asarray(rev)
                        avail = min(L - base, grp * FUSED_K)
                        for b in range(NBND):
                            yy = b * GY + gy; ch = _chan(b, p)
                            block = tt[yy, :, :FUSED_K, gx, :].reshape(grp * FUSED_K, TS)   # row = base + chunk*FK+slot
                            for gi_i, name in enumerate(_NAMES):
                                vals = block[:avail, gi_i * 4].numpy()
                                (colg[ch] if name == "col" else geomg[name])[idx[base:base + avail]] += vals
                _tac["accum"] += _now() - _t
    if _PROF:
        print("      [fb_grid] " + "  ".join(f"{kk}={1e3*vv:.1f}" for kk, vv in _tac.items())
              + f"  nbatch={nbatch} bands={NBND} tiles={GX*GYx}", flush=True)
    return geomg, colg


def _l1(dev, data=None, nt=1):
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*HOME), ttnn.CoreCoord(*HOME))])
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                           ttnn.ShardSpec(crs, [TS * nt, TS], ttnn.ShardOrientation.ROW_MAJOR))
    if data is None:
        return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, TS * nt, TS]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mc)
    return ttnn.from_torch(data.reshape(1, 1, TS, TS).float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                           device=dev, memory_config=mc)


def fused_backward(dev, params_rev, dLdC, Tfinal, ox=0, oy=0, S_init=None, return_state=False):
    """ox,oy = this tile's GLOBAL top-left pixel (so dx = (global x) - cx). dLdC/Tfinal/S_init are the
    tile's 32x32 sub-regions; Gaussian cx,cy are global. For chunking a dense tile, pass S_init (prev
    chunk's S) + Tfinal (prev chunk's T) and return_state=True to get the chunk's final S,T to thread on.
    Multi-tile = loop tiles + host-sum the per-Gaussian grads (cross-tile = host scalar sum).
    params_rev must be <= FUSED_K; padded with no-op dummies so K is a fixed compile-time constant."""
    nreal = len(params_rev)
    assert nreal <= FUSED_K, f"chunk {nreal} > FUSED_K {FUSED_K}"
    params_rev = list(params_rev) + [_DUMMY_G] * (FUSED_K - nreal)   # pad after real Gaussians (S/T unaffected)
    K = FUSED_K
    ii, jj = torch.meshgrid(torch.arange(TS), torch.arange(TS), indexing="ij")
    px, py = _l1(dev, (jj + ox).float()), _l1(dev, (ii + oy).float())
    dl = _l1(dev, dLdC.double())
    tf = _l1(dev, Tfinal.double())
    sz = _l1(dev, S_init.double() if S_init is not None else torch.zeros(TS, TS))
    s_out, t_out = _l1(dev), _l1(dev)                       # exported final S/T (chunk threading)
    outs = [_l1(dev, nt=K) for _ in range(7)]
    hp = dev.worker_core_from_logical_core(ttnn.CoreCoord(*HOME)); sx, sy = hp.x, hp.y
    NB = TS * TS * 4
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*HOME), ttnn.CoreCoord(*HOME))])

    def rt(arr):
        r = ttnn.RuntimeArgs(); r[HOME[0]][HOME[1]] = arr; return r
    cbf = lambda i, d: ttnn.CBDescriptor(total_size=d * NB, core_ranges=crs,
             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=NB)])
    ks = lambda s, arr, cfg, cta=[]: ttnn.KernelDescriptor(
        kernel_source=s, source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=crs, runtime_args=rt(arr), compile_time_args=cta, config=cfg)
    cargs = []
    for q in params_rev:
        cargs += [f2u(q["cx"]), f2u(q["cy"]), f2u(q["a"]), f2u(2 * q["b"]), f2u(q["c"]),
                  f2u(q["op"]), f2u(q["col"]), f2u(q["b"])]
    oaddr = [o.buffer_address() for o in outs]
    cbs = [cbf(i, 2) for i in (0, 1, 2, 24, 25, 26, 27)] + [cbf(i, 3) for i in (16, 17, 18, 19, 20, 21, 22)]
    prog = ttnn.ProgramDescriptor(kernels=[
        ks(READER, [sx, sy, px.buffer_address(), py.buffer_address(), dl.buffer_address(),
                    tf.buffer_address(), sz.buffer_address(), NB, K,
                    s_out.buffer_address(), t_out.buffer_address()], ttnn.ReaderConfigDescriptor()),
        ks(COMPUTE, cargs, ttnn.ComputeConfigDescriptor(), [K]),
        ks(WRITER, [sx, sy, K, NB] + oaddr, ttnn.WriterConfigDescriptor())],
        semaphores=[], cbs=cbs)
    ttnn.generic_op([px, outs[0]], prog)
    grads = {}
    for i, n in enumerate(_NAMES):
        t = ttnn.to_torch(outs[i]).reshape(K, TS, TS)
        grads[n] = t.reshape(K, -1).sum(dim=1).numpy()          # host reduce per-Gaussian (exact)
    if return_state:
        S = ttnn.to_torch(s_out).reshape(TS, TS).clone()
        T = ttnn.to_torch(t_out).reshape(TS, TS).clone()
        return grads, S, T
    return grads
