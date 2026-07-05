#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# model_tile_complexity — CPU model of per-tile depth complexity on a REAL trained scene, to size:
#   (1) how much alpha EARLY-TERMINATION actually saves (blends-until-T<1e-4 vs full K), and
#   (2) the hybrid-composite crossover: which tiles are small-K (triangular GEMM wins) vs deep
#       (serial+early-term wins), and whether a few heavy tiles Amdahl-dominate the frame.
#
# Uses a TRAINED ply (real opacities/scales — init gaussians barely saturate, trained ones saturate
# fast, so this MUST be a trained field) projected through a real COLMAP camera.
#   python scratchpad/model_tile_complexity.py [ply] [colmap_dataset] [ncams]

import sys, struct, math
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "docs" / "pathclear"))
from train_real import project_general, cov3d   # noqa: E402  (torch-only projection)

TS = int(__import__("os").environ.get("TS","32"))                        # tile edge; P=1024 px/tile (matches the device raster)
TSAT = 1e-4                    # transmittance early-term threshold (standard 3DGS)
FPU_SPEEDUP = 40.0             # matrix-engine op-throughput advantage over SFPU (order-of-magnitude)

def read_ply(path):
    f = open(path, "rb"); props = []
    assert f.readline().strip() == b"ply"
    n = 0
    while True:
        l = f.readline().decode("latin1").strip()
        if l.startswith("element vertex"): n = int(l.split()[-1])
        elif l.startswith("property"): props.append(l.split()[-1])
        elif l == "end_header": break
    data = np.frombuffer(f.read(n * len(props) * 4), dtype="<f4").reshape(n, len(props))
    idx = {p: i for i, p in enumerate(props)}
    g = lambda *ks: torch.tensor(np.stack([data[:, idx[k]] for k in ks], 1), dtype=torch.float64)
    return dict(mean=g("x", "y", "z"),
                op=g("opacity")[:, 0],
                scale=g("scale_0", "scale_1", "scale_2"),      # RAW log-scale: cov3d exp()s internally
                quat=g("rot_0", "rot_1", "rot_2", "rot_3"))

def first_camera(dataset):
    dataset = Path(dataset); sp = dataset / "sparse" / "0"
    if not sp.exists(): sp = dataset / "sparse"
    cams = {}
    with open(sp / "cameras.bin", "rb") as f:
        (ncam,) = struct.unpack("<Q", f.read(8))
        NPARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8}          # model_id -> #params
        for _ in range(ncam):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            npar = NPARAMS.get(model, 4)
            par = struct.unpack("<%dd" % npar, f.read(8 * npar))
            cams[cid] = (model, w, h, par)
    with open(sp / "images.bin", "rb") as f:
        (nimg,) = struct.unpack("<Q", f.read(8))
        iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<idddddddi", f.read(64))
        name = b""
        while (ch := f.read(1)) != b"\x00": name += ch
    model, w, h, par = cams[cid]
    if model in (0, 1):  fx = par[0]; fy = par[0] if model == 0 else par[1]; cx, cy = par[-2], par[-1]
    else:                fx, fy, cx, cy = par[0], par[1], par[2], par[3]
    q = torch.tensor([qw, qx, qy, qz], dtype=torch.float64); q = q / q.norm()
    w0, x, y, z = q
    R = torch.tensor([[1 - 2 * (y * y + z * z), 2 * (x * y - w0 * z), 2 * (x * z + w0 * y)],
                      [2 * (x * y + w0 * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w0 * x)],
                      [2 * (x * z - w0 * y), 2 * (y * z + w0 * x), 1 - 2 * (x * x + y * y)]], dtype=torch.float64)
    t = torch.tensor([tx, ty, tz], dtype=torch.float64)
    return R, t, float(fx), float(fy), float(cx), float(cy), int(w), int(h), name.decode()

def main():
    ply = sys.argv[1] if len(sys.argv) > 1 else "work/stump_test_v0/train/train_001000.ply"
    ds  = sys.argv[2] if len(sys.argv) > 2 else "work/nerf_data/stump"
    P = read_ply(ply)
    R, t, fx, fy, cx, cy, W, H, name = first_camera(ds)
    # downscale intrinsics to a tractable render (match ~device TS grid); keep aspect
    SCALE = 1600.0 / max(W, H) if max(W, H) > 1600 else 1.0
    fx, fy, cx, cy, W, H = fx * SCALE, fy * SCALE, cx * SCALE, cy * SCALE, int(W * SCALE), int(H * SCALE)
    ntx, nty = (W + TS - 1) // TS, (H + TS - 1) // TS
    print(f"scene: {ply}  N={P['mean'].shape[0]}  cam={name} {W}x{H} ({ntx}x{nty} tiles)")

    u, v, zc, (ca, cb, cc) = project_general(P, R, t, fx, fy, cx, cy)
    op = torch.sigmoid(P["op"])
    det = ca * cc - cb * cb                                  # 1/det(Σ2D); Σ2D diag = cc/det, ca/det
    sxx = (cc / det).clamp(min=1e-6); syy = (ca / det).clamp(min=1e-6)
    rx = 3 * sxx.sqrt(); ry = 3 * syy.sqrt()                 # 3σ AABB radii (px)
    vis = (zc > 0.05) & (u > -50) & (u < W + 50) & (v > -50) & (v < H + 50) & (op > 1.0 / 255)
    print(f"  visible gaussians: {int(vis.sum())}/{vis.numel()}   median 3σ radius: {float(rx[vis].median()):.1f}px")

    # bin: for each visible gaussian, the tiles its 3σ AABB overlaps
    tiles = {}
    uu, vv, rxx, ryy, zz = u[vis], v[vis], rx[vis], ry[vis], zc[vis]
    gi = torch.nonzero(vis)[:, 0]
    for k in range(uu.shape[0]):
        tx0 = max(0, int((uu[k] - rxx[k]) // TS)); tx1 = min(ntx - 1, int((uu[k] + rxx[k]) // TS))
        ty0 = max(0, int((vv[k] - ryy[k]) // TS)); ty1 = min(nty - 1, int((vv[k] + ryy[k]) // TS))
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                tiles.setdefault((tx, ty), []).append(int(gi[k]))

    Ks = np.array([len(l) for l in tiles.values()])
    ntiles = ntx * nty
    ncov = len(tiles)                                        # non-empty tiles
    print(f"  non-empty tiles: {ncov}/{ntiles}   K per tile: mean {Ks.mean():.1f}  median {int(np.median(Ks))}  "
          f"p90 {int(np.percentile(Ks,90))}  p99 {int(np.percentile(Ks,99))}  max {Ks.max()}")
    for thr in (16, 32, 48, 64):
        f_t = float((Ks <= thr).mean()); f_w = float(Ks[Ks <= thr].sum()) / Ks.sum()
        print(f"    K<= {thr:3d}: {f_t*100:5.1f}% of tiles, {f_w*100:5.1f}% of total K-mass")

    # per-tile early-termination depth: front-to-back, count blends until every pixel has T<TSAT
    yy, xxg = torch.meshgrid(torch.arange(TS).double(), torch.arange(TS).double(), indexing="ij")
    tot_full = 0.0; tot_et = 0.0; tot_simd = 0.0; tot_tri = 0.0; tot_hyb = 0.0; heavy = []
    for (tx, ty), lst in tiles.items():
        order = sorted(lst, key=lambda i: float(zc[i]))
        K = len(order); Pn = TS * TS
        px = xxg + tx * TS; py = yy + ty * TS
        T = torch.ones(TS, TS); blends_px = torch.zeros(TS, TS); simd_depth = 0
        for i in order:
            act = T > TSAT
            if not act.any(): break
            simd_depth += 1                                  # a SIMD tile processes this g if ANY lane active
            dx = px - u[i]; dy = py - v[i]
            al = (op[i] * torch.exp(-0.5 * (ca[i] * dx * dx + 2 * cb[i] * dx * dy + cc[i] * dy * dy))).clamp(max=0.99)
            blends_px += act.double()
            T = torch.where(act, T * (1 - al), T)
        et = float(blends_px.sum())                          # per-pixel-ideal ET (MIMD: x280/baby-RISC)
        simd = simd_depth * Pn                               # SIMD-achievable ET (vector engine: stop when WHOLE tile saturates)
        tot_simd += simd
        full = K * Pn
        tri = (K * K * Pn) / FPU_SPEEDUP                     # triangular GEMM: K^2*P FLOPs on the ~40x engine
        tot_full += full; tot_et += et; tot_tri += tri; tot_hyb += min(et, tri)
        heavy.append((et, K, (tx, ty)))
    print(f"\n  COMPOSITE WORK (relative op-cost units, whole frame):")
    print(f"    serial full-K            : {tot_full/1e6:8.1f}  (no early-term, no matmul)")
    print(f"    SIMD early-term (vector) : {tot_simd/1e6:8.1f}   ({tot_full/tot_simd:.2f}x vs full-K)  <- achievable on SFPU")
    print(f"    per-pixel ET (MIMD/x280) : {tot_et/1e6:8.1f}   ({tot_full/tot_et:.2f}x vs full-K)  <- needs scalar per-pixel")
    print(f"    triangular-matmul (all)  : {tot_tri/1e6:8.1f}   ({tot_et/tot_tri:.2f}x vs serial+ET)")
    print(f"    HYBRID (min per tile)    : {tot_hyb/1e6:8.1f}   ({tot_et/tot_hyb:.2f}x vs serial+ET, "
          f"{tot_full/tot_hyb:.1f}x vs full-K)")
    heavy.sort(reverse=True)
    top = sum(h[0] for h in heavy[:max(1, ncov // 100)])     # top 1% of tiles by ET-work
    print(f"    Amdahl: top 1% heaviest tiles = {top/tot_et*100:.1f}% of serial+ET work "
          f"(heaviest tile K={heavy[0][1]}, {heavy[0][0]/1e3:.0f}k blend-ops)")

if __name__ == "__main__":
    main()
