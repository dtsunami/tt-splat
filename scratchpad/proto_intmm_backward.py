#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# proto_intmm_backward — NUMERICAL de-risk: does the 2-limb int8 matmul EXPONENT survive the BACKWARD?
#
# Dan picked the backward raster eval as the first int-matmul live wire (the "55% bank"). The int-matmul
# target is the Gaussian exponent recompute (m17_fused_backward COMPUTE lines 91-94 / proto_refuse 89-92):
# power = a·dx²+2b·dx·dy+c·dy² — the SAME conic eval as the forward, so the whitened 2-limb surrogate
# (proto_intmm_raster) lifts directly: v=[sa·dx+m12·dy, m22·dy] via 2 int8 limb-matmuls, exponent=-½|v|².
#
# BUT backward is grad-sensitive: the 7 grads scale the exponent error by dx², by base=dLda·alpha·(-½),
# by (a·dx+b·dy). Before writing ANY device kernel we answer: do the surrogate-exponent grads stay under
# the m17 gate (err/scale < 2e-2)? Integer-limb matmul is FPU-EXACT (proto_intmm_raster: max|Δ|=0 vs host
# int matmul, and 128·Ehi+Elo ≲ 1.5e6 ≪ 2²⁴ is fp32-exact), so this float64 CPU study faithfully predicts
# on-device grads — no chip needed to retire the #1 risk.
#
# Model: matmul does the EXPONENT only; the SFPU still owns exp + the 7 grads with the EXACT conic (a,b,c)
# and dx,dy. So we swap gexp_exact -> gexp_surrogate everywhere it appears and keep everything else exact.
#
#   python scratchpad/proto_intmm_backward.py

import math, torch

TS, P = 32, 1024
GATE = 2e-2


def whiten_limbs(a, b, c, gx, gy):
    """Whitened surrogate coeffs psi[3,2K] (interleaved v1,v2), split to two int8 limbs + per-col scale.
    v1 = sa·dx + m12·dy, v2 = m22·dy  (Cholesky of the conic Σ⁻¹ = MᵀM) so -½|v|² == -½(a dx²+2b dxdy+c dy²)."""
    sa = a.clamp(min=1e-8).sqrt(); m12 = b / sa; m22 = (c - b * b / a).clamp(min=0).sqrt()
    K = a.numel()
    psi = torch.zeros(3, 2 * K, dtype=torch.float64)
    psi[0, 0::2] = sa; psi[1, 0::2] = m12; psi[2, 0::2] = -(sa * gx + m12 * gy)   # v1 col
    psi[1, 1::2] = m22; psi[2, 1::2] = -(m22 * gy)                                # v2 col
    s = psi.abs().amax(0, keepdim=True).clamp(min=1e-12) / (127 * 128)            # [1,2K] per-column scale
    q = torch.round(psi / s); hi = torch.round(q / 128); lo = q - hi * 128        # two int8 limbs in [-127,127]
    assert hi.abs().max() <= 127 and lo.abs().max() <= 127, "limb overflow — widen scale"
    return hi, lo, s


def surrogate_exponent(a, b, c, gx, gy):
    """Reconstruct exponent=-½|v|² via the exact-integer 2-limb matmul (as the FPU would, bit-for-bit)."""
    K = a.numel()
    ii, jj = torch.meshgrid(torch.arange(TS), torch.arange(TS), indexing="ij")
    px, py = jj.reshape(-1).double(), ii.reshape(-1).double()
    phi = torch.stack([px, py, torch.ones(P, dtype=torch.float64)], dim=1)         # [P,3] exact small ints
    hi, lo, s = whiten_limbs(a, b, c, gx, gy)
    Ehi = phi @ hi; Elo = phi @ lo                                                 # exact integer matmuls (FPU-exact)
    v = (128.0 * Ehi + Elo) * s                                                    # [P,2K] fp32-exact reconstruction
    v1, v2 = v[:, 0::2], v[:, 1::2]
    return (-0.5 * (v1 * v1 + v2 * v2)).T.reshape(K, TS, TS)                        # [K,32,32]


def backward(G, gexp_mode="exact"):
    """m17 reverse-blend backward for K gaussians on one 32x32 tile. gexp_mode: 'exact' or 'surrogate'
    (surrogate swaps ONLY the exponent; dx,dy,a,b,c in the grad factors stay exact — the real integration)."""
    K = len(G)
    ii, jj = torch.meshgrid(torch.arange(TS), torch.arange(TS), indexing="ij")
    PX, PY = jj.double(), ii.double()
    dLdC = torch.rand(TS, TS, generator=torch.Generator().manual_seed(0)).double()
    if gexp_mode == "surrogate":
        a = torch.tensor([q["a"] for q in G]); b = torch.tensor([q["b"] for q in G]); c = torch.tensor([q["c"] for q in G])
        gx = torch.tensor([q["cx"] for q in G]); gy = torch.tensor([q["cy"] for q in G])
        sexp = surrogate_exponent(a.double(), b.double(), c.double(), gx.double(), gy.double())
    grads = {k: [0.0] * K for k in ["col", "op", "a", "b", "c", "cx", "cy"]}
    S = torch.zeros(TS, TS).double(); Trun = torch.ones(TS, TS).double()
    for g in range(K):
        q = G[g]; dx, dy = PX - q["cx"], PY - q["cy"]
        if gexp_mode == "surrogate":
            gexp = torch.exp(sexp[g])                                              # int-matmul exponent
        else:
            gexp = torch.exp(-0.5 * (q["a"] * dx * dx + 2 * q["b"] * dx * dy + q["c"] * dy * dy))
        alpha = q["op"] * gexp
        rec = 1 / (1 - alpha); Ti = Trun * rec; w = Ti * alpha
        dCda = Ti * q["col"] - S * rec; dLda = dLdC * dCda; base = dLda * alpha * (-0.5)
        grads["col"][g] = float((dLdC * w).sum()); grads["op"][g] = float((dLda * gexp).sum())
        grads["a"][g] = float((base * dx * dx).sum()); grads["b"][g] = float((base * 2 * dx * dy).sum())
        grads["c"][g] = float((base * dy * dy).sum())
        grads["cx"][g] = float((base * (-2) * (q["a"] * dx + q["b"] * dy)).sum())
        grads["cy"][g] = float((base * (-2) * (q["b"] * dx + q["c"] * dy)).sum())
        S = S + w * q["col"]; Trun = Ti
    return grads


def compare(G, label):
    ex, sur = backward(G, "exact"), backward(G, "surrogate")
    K = len(G)
    scale = max(abs(ex[k][g]) for k in ex for g in range(K))
    worst, worst_where = 0.0, ""
    per = {}
    for k in ex:
        e = max(abs(sur[k][g] - ex[k][g]) for g in range(K)) / scale
        per[k] = e
        if e > worst: worst, worst_where = e, k
    tag = "OK " if worst < GATE else "FAIL"
    print(f"  [{tag}] {label:22s} K={K}  worst_err/scale={worst:.2e} @{worst_where}  "
          f"(gate {GATE:.0e})  | per-grad: " + " ".join(f"{k}={per[k]:.1e}" for k in ["a", "b", "c", "cx", "cy", "op", "col"]))
    return worst < GATE


def main():
    # m17's own validation scenes (centers inside the 32x32 tile, conics ~0.05)
    G2 = [dict(cx=12.0, cy=16.0, a=0.06, b=0.004, c=0.05, op=0.6, col=0.7),
          dict(cx=18.0, cy=14.0, a=0.05, b=-0.003, c=0.06, op=0.5, col=0.4)]
    G4 = G2 + [dict(cx=20.0, cy=20.0, a=0.07, b=0.002, c=0.05, op=0.45, col=0.55),
               dict(cx=10.0, cy=22.0, a=0.05, b=-0.004, c=0.07, op=0.7, col=0.3)]
    # harder: tighter conics (sharper gaussians -> steeper exponent -> stresses the surrogate) + more overlap
    g = torch.Generator().manual_seed(7)
    Ghard = []
    for _ in range(8):
        s1 = 2 + float(torch.rand(1, generator=g)) * 3; s2 = 2 + float(torch.rand(1, generator=g)) * 3
        th = float(torch.rand(1, generator=g)) * math.pi
        ct, st = math.cos(th), math.sin(th); R = torch.tensor([[ct, -st], [st, ct]])
        M = torch.inverse(R @ torch.diag(torch.tensor([s1 ** 2, s2 ** 2])) @ R.T)
        Ghard.append(dict(cx=10 + float(torch.rand(1, generator=g)) * 12, cy=10 + float(torch.rand(1, generator=g)) * 12,
                          a=float(M[0, 0]), b=float(M[0, 1]), c=float(M[1, 1]),
                          op=0.4 + float(torch.rand(1, generator=g)) * 0.4, col=0.3 + float(torch.rand(1, generator=g)) * 0.6))

    print("int-matmul EXPONENT through the m17 backward — surrogate grads vs exact grads")
    ok = True
    ok &= compare(G2, "m17 G2")
    ok &= compare(G4, "m17 G4")
    ok &= compare(Ghard, "hard (tight/overlap x8)")
    print("VERDICT:", "PASS — surrogate exponent survives the backward, proceed to device kernel"
          if ok else "FAIL — int-matmul backward not viable at 2-limb; needs 3-limb or rethink")


if __name__ == "__main__":
    main()
