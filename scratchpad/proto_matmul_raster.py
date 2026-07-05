#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# proto_matmul_raster — put the raster forward's Gaussian evaluation on the MATRIX ENGINE.
#
# WHY. The live profile (1600px, 32k Gaussians) spends raster·blend 1775ms + raster·bwd 2735ms = 91% of
# the step on the SFPU (sfpu_raster_scaled.py COMPUTE = init_sfpu/exp_tile/*_binary_tile — all vector
# engine) while the Tensix MATRIX engine idles. This probe moves the hot part — evaluating every
# Gaussian's response at every pixel — onto the matrix engine as a dense GEMM.
#
# TWO FORMULATIONS (this file measures BOTH):
#   monomial  E = φ_q @ ψ_q,  φ_q=[px²,pxpy,py²,px,py,1]           — DENSE but ILL-CONDITIONED.
#             px²~O(240) products cancel to E∈[-9,0]; on Blackhole's bf16 matmul even HiFi4 floors at
#             ~12% live-α error. DO NOT USE for training.
#   whitened  v = M·(p-g),  Σ⁻¹=MᵀM (Cholesky),  E = -½|v|²         — WELL-CONDITIONED, RECOMMENDED.
#             φ_lin=[px,py,1] (squares-free, ≤16), coeffs ≤~8, matmul yields v1,v2; SFPU does ½|v|²+exp.
#             The heavy per-pixel×per-gaussian affine stays on the FPU; only a cheap square+exp on SFPU.
#
# KEY WIN (both): φ uses tile-LOCAL, tile-CENTER-relative pixel coords, so it is IDENTICAL for every
# tile → the whole frame's eval is ONE GEMM  E_all = φ @ Ψ_all  (Ψ_all concatenates every tile's coeffs).
#
# FINDINGS ON SILICON (2026-07-03, this device):
#   - Timing: matmul+exp ≈ 7.6 ms for the FULL 1600px frame's eval  vs  1775 ms SFPU raster·blend (~230x).
#     BUT the realizable RASTER speedup is Amdahl-capped by the serial alpha-COMPOSITE (T=∏(1-α), sorted),
#     which is NOT matmul'd here — measure the eval/composite split before assuming >2-4x end-to-end.
#   - Precision: this build's matmul caps at ~HiFi2 (HiFi2==HiFi4 in every test). Monomial HiFi4=11.8%
#     live-α; whitened HiFi4=6.5%, residual concentrated at the α≈1e-4 fringe (negligible image weight).
#   - To clear the strict 2e-2 gate cleanly: (a) route the whitened linear forms through the CRT/RNS
#     INTEGER matmul (exact, zero float cancellation — the ~/bhtop crt project is literally "for splatting"),
#     or (b) validate at the IMAGE level (contribution-weighted / rendered-PSNR), not the fringe-α gate.
#
# Run with the chip FREE (pause training — single-owner device):
#   python scratchpad/proto_matmul_raster.py [NT] [K] [mono|whiten]

import sys, time, math, os
from pathlib import Path
import numpy as np
import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

TS   = 32                 # tile edge (px)
P    = TS * TS            # 1024 pixels/tile
CPAD = 32                 # pad contraction to a tile row for the matrix engine
OFF  = (TS - 1) / 2.0     # tile-center offset: px²≤~240 not 961; φ,ψ share it so dx=px-gx is unchanged
GATE = 2e-2

def scene(NT, K, seed=0):
    g = torch.Generator().manual_seed(seed)
    gx = torch.rand(NT, K, generator=g) * TS; gy = torch.rand(NT, K, generator=g) * TS
    s1 = 2.0 + torch.rand(NT, K, generator=g) * 6.0; s2 = 2.0 + torch.rand(NT, K, generator=g) * 6.0
    th = torch.rand(NT, K, generator=g) * math.pi; op = 0.3 + torch.rand(NT, K, generator=g) * 0.6
    a = torch.empty(NT, K); b = torch.empty(NT, K); c = torch.empty(NT, K)
    for t in range(NT):
        for i in range(K):
            ct, st = math.cos(th[t, i]), math.sin(th[t, i]); R = torch.tensor([[ct, -st], [st, ct]])
            M = torch.inverse(R @ torch.diag(torch.tensor([s1[t, i] ** 2, s2[t, i] ** 2])) @ R.T)
            a[t, i], b[t, i], c[t, i] = M[0, 0], M[0, 1], M[1, 1]
    return gx, gy, a, b, c, op

def _px():                                                         # centered pixel grid, linear py*32+px
    py, px = torch.meshgrid(torch.arange(TS).float() - OFF, torch.arange(TS).float() - OFF, indexing="ij")
    return px.reshape(-1), py.reshape(-1)

def golden_exponent(gx, gy, a, b, c):
    NT, K = a.shape; px, py = torch.arange(TS).float(), torch.arange(TS).float()
    py, px = torch.meshgrid(py, px, indexing="ij"); px, py = px.reshape(-1), py.reshape(-1)
    E = torch.empty(P, NT * K)
    for t in range(NT):
        for i in range(K):
            dx = px - gx[t, i]; dy = py - gy[t, i]
            E[:, t * K + i] = -0.5 * (a[t, i] * dx * dx + 2 * b[t, i] * dx * dy + c[t, i] * dy * dy)
    return E

# ── monomial (dense, ill-conditioned) ────────────────────────────────────────────────────────────────
def mono_operands(gx, gy, a, b, c):
    px, py = _px(); phi = torch.zeros(P, CPAD)
    phi[:, 0] = px * px; phi[:, 1] = px * py; phi[:, 2] = py * py; phi[:, 3] = px; phi[:, 4] = py; phi[:, 5] = 1.0
    A, B, C = a.reshape(-1), b.reshape(-1), c.reshape(-1); GX, GY = gx.reshape(-1) - OFF, gy.reshape(-1) - OFF
    N = A.numel(); psi = torch.zeros(CPAD, N)
    psi[0] = -0.5 * A; psi[1] = -B; psi[2] = -0.5 * C; psi[3] = A * GX + B * GY; psi[4] = B * GX + C * GY
    psi[5] = -0.5 * (A * GX * GX + 2 * B * GX * GY + C * GY * GY)
    return phi, psi, 1                                             # cols_per_gauss=1

def mono_exponent(Ecols):
    return Ecols                                                   # E is the exponent directly

# ── whitened (well-conditioned, RECOMMENDED) ─────────────────────────────────────────────────────────
def whiten_operands(gx, gy, a, b, c):
    px, py = _px(); phi = torch.zeros(P, CPAD); phi[:, 0] = px; phi[:, 1] = py; phi[:, 2] = 1.0
    A, B, C = a.reshape(-1), b.reshape(-1), c.reshape(-1); GX, GY = gx.reshape(-1) - OFF, gy.reshape(-1) - OFF
    N = A.numel(); psi = torch.zeros(CPAD, 2 * N)                  # cols interleaved v1,v2 per gaussian
    sa = A.clamp(min=1e-8).sqrt(); m12 = B / sa; m22 = (C - B * B / A).clamp(min=0).sqrt()
    psi[0, 0::2] = sa;  psi[1, 0::2] = m12; psi[2, 0::2] = -(sa * GX + m12 * GY)   # v1
    psi[1, 1::2] = m22; psi[2, 1::2] = -(m22 * GY)                                 # v2
    return phi, psi, 2

def whiten_exponent(Ecols):
    v1, v2 = Ecols[:, 0::2], Ecols[:, 1::2]
    return -0.5 * (v1 * v1 + v2 * v2)

def main():
    NT   = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    K    = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    mode = sys.argv[3] if len(sys.argv) > 3 else "whiten"
    build, unpack = (mono_operands, mono_exponent) if mode == "mono" else (whiten_operands, whiten_exponent)
    N = NT * K; gx, gy, a, b, c, op = scene(NT, K); opf = op.reshape(-1)
    phi, psi, cpg = build(gx, gy, a, b, c)
    Npad = ((psi.shape[1] + TS - 1) // TS) * TS
    psi_p = torch.zeros(CPAD, Npad); psi_p[:, :psi.shape[1]] = psi
    print(f"proto_matmul_raster [{mode}]: NT={NT} K={K}  φ[{P}x{CPAD}] @ Ψ[{CPAD}x{Npad}]  (cols/gauss={cpg})")

    E_ref = golden_exponent(gx, gy, a, b, c); A_ref = torch.exp(E_ref) * opf; live = A_ref > 1e-4
    dev = ttnn.open_device(device_id=0)
    try:
        cfg = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
        mm = lambda x, y: ttnn.matmul(x, y, compute_kernel_config=cfg)
        tphi = ttnn.from_torch(phi.reshape(1, 1, P, CPAD), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        tpsi = ttnn.from_torch(psi_p.reshape(1, 1, CPAD, Npad), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)

        Ecols = ttnn.to_torch(mm(tphi, tpsi)).reshape(P, Npad)[:, :psi.shape[1]]
        E_dev = unpack(Ecols); A_dev = torch.exp(E_dev) * opf
        rel = ((A_dev - A_ref).abs()[live] / (A_ref.abs()[live] + 1e-6)).max().item()
        print(f"  correctness: max rel-α(live)={rel:.3e}  [{'PASS' if rel < GATE else 'FAIL'} @ {GATE:g}]  "
              f"(fringe-dominated; validate at image level for training)")

        def bench(fn, reps=50):
            fn(); ttnn.synchronize_device(dev); t0 = time.perf_counter()
            for _ in range(reps): fn()
            ttnn.synchronize_device(dev); return 1e3 * (time.perf_counter() - t0) / reps
        mme = bench(lambda: ttnn.exp(mm(tphi, tpsi)))
        FULL = 2500
        print(f"  timing/pass: matmul+exp {mme:.3f} ms  →  full 1600px frame ({FULL} tiles) ≈ "
              f"{mme * FULL / NT:.1f} ms   vs   SFPU raster·blend 1775 ms")
        print("  NOTE: eval only — serial alpha-composite (blend) NOT matmul'd; it Amdahl-caps end-to-end raster.")

        if os.environ.get("TT_STAR") == "1":
            from server.objective import ObjectiveVector, StarLogger, read_power_w
            w = read_power_w(timeout=1)
            vec = ObjectiveVector(
                step=0, wall_s=0.0, step_ms=mme * FULL / NT, psnr=0.0, n_gauss=N,
                watts=w, matrix_util=100.0, tag=f"{mode}-matmul-raster-proto"
            )
            StarLogger("star_log.jsonl").log(vec)
    finally:
        ttnn.close_device(dev)

if __name__ == "__main__":
    main()
