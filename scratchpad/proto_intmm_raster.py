#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# proto_intmm_raster — the raster surrogate field as an INTEGER (2-limb fixed-point) matmul on Tensix.
#
# Framing (per Dan): TT converts everything to int in the datapath anyway — so stop fighting the bf16
# float container and make the fixed-point explicit. The whitened surrogate field v = M·(p-g) (Cholesky
# Σ⁻¹=MᵀM, exponent = -½|v|²) is well-conditioned; quantize its coeffs to a 2-limb int8 fixed point:
#     ψ/s = hi·128 + lo,   hi,lo ∈ [-127,127]   (both bf16-EXACT → FPU products are exact, no cancellation)
# φ_lin = [px,py,1] are exact small ints too. Two limb-matmuls on the MATRIX engine, reconstruct in fp32:
#     v = ( 128·(φ@hi) + (φ@lo) )·s          — ~15-bit exact, LoFi fidelity suffices (inputs are integers)
# Then the SFPU does ½|v|² + exp (the surrogate → alpha), and the serial composite blends (not here).
#
# Packer/unpacker note: the win depends on the operands reaching SrcA/SrcB as exact integers. bf16 holds
# every integer ≤256 exactly; the limbs are ≤127, so unpack fp32→bf16 is lossless for them and the DST
# fp32-accum of φ(≤31)·limb(≤127)·K(3) ≈ 1.2e4 ≪ 2²⁴ is exact. No HiFi needed — LoFi is exact here.
#
# CPU-validated: 2-limb contrib-weighted-L1=3.3e-4 (fp32=3.7e-8; int8-single=4e-2 FAILS; int12=2.7e-3).
# Run chip-free:  python scratchpad/proto_intmm_raster.py [NT] [K]

import sys, time, math, os
from pathlib import Path
import torch, ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

TS, P, CPAD = 32, 1024, 32

def scene(NT, K, seed=5):
    g = torch.Generator().manual_seed(seed)
    gx = torch.rand(NT, K, generator=g) * TS; gy = torch.rand(NT, K, generator=g) * TS
    s1 = 2 + torch.rand(NT, K, generator=g) * 6; s2 = 2 + torch.rand(NT, K, generator=g) * 6
    th = torch.rand(NT, K, generator=g) * math.pi; op = 0.3 + torch.rand(NT, K, generator=g) * 0.6
    a = torch.empty(NT, K); b = torch.empty(NT, K); c = torch.empty(NT, K)
    for t in range(NT):
        for i in range(K):
            ct, st = math.cos(th[t, i]), math.sin(th[t, i]); R = torch.tensor([[ct, -st], [st, ct]])
            M = torch.inverse(R @ torch.diag(torch.tensor([s1[t, i] ** 2, s2[t, i] ** 2])) @ R.T)
            a[t, i], b[t, i], c[t, i] = M[0, 0], M[0, 1], M[1, 1]
    return gx, gy, a, b, c, op

def golden(gx, gy, a, b, c):
    py, px = torch.meshgrid(torch.arange(TS).float(), torch.arange(TS).float(), indexing="ij")
    px, py = px.reshape(-1), py.reshape(-1); NT, K = a.shape; E = torch.empty(P, NT * K)
    for t in range(NT):
        for i in range(K):
            dx = px - gx[t, i]; dy = py - gy[t, i]
            E[:, t * K + i] = -0.5 * (a[t, i] * dx * dx + 2 * b[t, i] * dx * dy + c[t, i] * dy * dy)
    return E

def main():
    NT = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    K  = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    N = NT * K; gx, gy, a, b, c, op = scene(NT, K); opf = op.reshape(-1)
    Eref = golden(gx, gy, a, b, c); Aref = torch.exp(Eref) * opf; live = Aref > 1e-4

    # φ_lin [P,32]: cols px,py,1 (exact ints)
    py, px = torch.meshgrid(torch.arange(TS).float(), torch.arange(TS).float(), indexing="ij")
    px, py = px.reshape(-1), py.reshape(-1); phi = torch.zeros(P, CPAD)
    phi[:, 0] = px; phi[:, 1] = py; phi[:, 2] = 1.0
    # ψ [3, 2N] interleaved v1,v2; then 2-limb split
    A, B, C = a.reshape(-1), b.reshape(-1), c.reshape(-1); GX, GY = gx.reshape(-1), gy.reshape(-1)
    sa = A.clamp(min=1e-8).sqrt(); m12 = B / sa; m22 = (C - B * B / A).clamp(min=0).sqrt()
    psi = torch.zeros(3, 2 * N)
    psi[0, 0::2] = sa; psi[1, 0::2] = m12; psi[2, 0::2] = -(sa * GX + m12 * GY)
    psi[1, 1::2] = m22; psi[2, 1::2] = -(m22 * GY)
    s = psi.abs().amax(0, keepdim=True).clamp(min=1e-12) / (127 * 128)      # [1,2N] per-column scale
    q = torch.round(psi / s); hi = torch.round(q / 128); lo = q - hi * 128  # two int8 limbs
    W = ((2 * N + TS - 1) // TS) * TS
    def pad(t): p = torch.zeros(CPAD, W); p[:3, :2 * N] = t; return p

    dev = ttnn.open_device(device_id=0)
    try:
        # HiFi keeps the FULL 8-bit bf16 input (LoFi truncates it, corrupting even ints ≤127). For INTEGER
        # limbs ≤127 the products are then EXACT — HiFi's fractional-precision cap is irrelevant here.
        cfg = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                     math_approx_mode=False, fp32_dest_acc_en=True)
        def T(t, H, Wd, dt=ttnn.bfloat16): return ttnn.from_torch(t.reshape(1, 1, H, Wd), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
        tphi = T(phi, P, CPAD); thi = T(pad(hi), CPAD, W); tlo = T(pad(lo), CPAD, W)
        mm = lambda x, y: ttnn.matmul(x, y, compute_kernel_config=cfg)

        Ehi = ttnn.to_torch(mm(tphi, thi)).reshape(P, W)[:, :2 * N]
        Elo = ttnn.to_torch(mm(tphi, tlo)).reshape(P, W)[:, :2 * N]
        v = (128.0 * Ehi + Elo) * s                                        # reconstruct, [P,2N]
        v1, v2 = v[:, 0::2], v[:, 1::2]; sf = -0.5 * (v1 * v1 + v2 * v2); A_ = torch.exp(sf) * opf
        rel = ((A_ - Aref).abs()[live] / (Aref.abs()[live] + 1e-6)).max().item()
        wl1 = ((A_ - Aref).abs() * Aref).sum().item() / (Aref.sum().item() + 1e-9)
        # is each limb-matmul exact? (integer inputs, LoFi) — compare to host int matmul
        exact = (Ehi - (phi @ pad(hi))).abs().max().item()
        print(f"2-limb int8 raster surrogate  NT={NT} K={K}")
        print(f"  limb-matmul exactness (LoFi, int inputs): max|Δ|={exact:.2e}  (0 ⇒ FPU integer-exact)")
        print(f"  rel-α(live) max={rel:.3e}   contrib-weighted-L1={wl1:.3e}  (image-level metric; CPU ref 3.3e-4)")

        def bench(fn, reps=50):
            fn(); ttnn.synchronize_device(dev); t0 = time.perf_counter()
            for _ in range(reps): fn()
            ttnn.synchronize_device(dev); return 1e3 * (time.perf_counter() - t0) / reps
        two = bench(lambda: (mm(tphi, thi), mm(tphi, tlo)))
        print(f"  timing: 2 limb-matmuls {two:.3f} ms/pass  →  full frame (2500 tiles) ≈ {two*2500/NT:.1f} ms"
              f"  vs 1775 ms SFPU raster·blend")
        print("  NOTE: surrogate/eval only; serial alpha-composite still SFPU (Amdahl cap — measure the split).")

        if os.environ.get("TT_STAR") == "1":
            from server.objective import ObjectiveVector, log_point, read_power_w
            full_ms = two * 2500 / NT
            vec = ObjectiveVector(
                step=0, wall_s=round(full_ms / 1e3, 4), step_ms=round(full_ms, 3), n_gauss=N,
                psnr=None,                            # eval-only probe: quality is eval_err, not full-render PSNR
                watts=read_power_w(),                 # default timeout — one-shot, want a real reading
                matrix_util=None,                     # NOT fabricated: no profiler here, so util is unmeasured
                eval_err=round(wl1, 6),               # contrib-weighted-L1 vs golden — the validated quality metric
                kernel_path={"raster": "intmm"}, tag="intmm:raster(proto)",
                stage_ms={"raster": round(full_ms, 3), "limb_pass_ms": round(two, 4)})
            out = os.environ.get("TT_STAR_LOG", "star_log.jsonl")
            log_point(out, vec)
            print(f"  [star] intmm:raster point -> {out}  step_ms={full_ms:.1f} eval_err={wl1:.2e} watts={vec.watts}")
    finally:
        ttnn.close_device(dev)

if __name__ == "__main__":
    main()
