#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# proto_intmm_exp_affine — DIRECTION B ("affine-plane") of the int-matmul backward exponent, on device.
#
# The backward exponent is -½|v|², v1=sa·dx+m12·dy, v2=m22·dy (whitened conic). Both vi are AFFINE in the
# pixel (i=row, j=col): v1[i,j]=sa·j+m12·i+off1, v2[i,j]=m22·i+off2. An affine plane is a rank-2 matmul:
#     v = A @ B ,  A[i,:]=[1, i, 0..]  (CONSTANT, row-index only)
#     B1[:,j]=[sa·j+off1, m12, 0..]^T  (per-gaussian);  B2[:,j]=[off2, m22, 0..]^T
# so (A@B1)[i,j] = (sa·j+off1) + i·m12 = v1  — lands DIRECTLY as a [32,32] pixel tile, NO transpose.
# Batch every gaussian by stacking B side-by-side: A[32,32] @ Bstack[32,32K] -> [32,32K], output tile g IS
# gaussian g's [32,32] v-field. Contrast direction A (proto_intmm_raster): tiny operand, but output is
# [pixel⊗coord] and needs an in-kernel transpose_wh to re-lay-out. This trades a bit more operand upload
# for zero transpose.
#
# Forces fp32 matmul OUTPUT (the on-silicon correction: bf16 output rounds ~1.2e4-magnitude accums at
# granularity 32 -> max|Δ|=16). Verifies v and the exponent field vs the exact whitened golden on device.
#   python scratchpad/proto_intmm_exp_affine.py [K]

import sys, os, time, math
from pathlib import Path
import torch, ttnn
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server.objective import ObjectiveVector, log_point, read_power_w

TS, P = 32, 1024


def scene(K, seed=5):
    g = torch.Generator().manual_seed(seed)
    gx = 8 + torch.rand(K, generator=g) * 16; gy = 8 + torch.rand(K, generator=g) * 16
    s1 = 2 + torch.rand(K, generator=g) * 4; s2 = 2 + torch.rand(K, generator=g) * 4
    th = torch.rand(K, generator=g) * math.pi
    a = torch.empty(K); b = torch.empty(K); c = torch.empty(K)
    for i in range(K):
        ct, st = math.cos(th[i]), math.sin(th[i]); R = torch.tensor([[ct, -st], [st, ct]])
        M = torch.inverse(R @ torch.diag(torch.tensor([s1[i] ** 2, s2[i] ** 2])) @ R.T)
        a[i], b[i], c[i] = M[0, 0], M[0, 1], M[1, 1]
    return gx, gy, a, b, c


def golden_exponent(gx, gy, a, b, c):
    ii, jj = torch.meshgrid(torch.arange(TS), torch.arange(TS), indexing="ij")
    PX, PY = jj.double(), ii.double(); K = a.numel(); E = torch.empty(K, TS, TS, dtype=torch.float64)
    for i in range(K):
        dx, dy = PX - gx[i].double(), PY - gy[i].double()
        E[i] = -0.5 * (a[i].double() * dx * dx + 2 * b[i].double() * dx * dy + c[i].double() * dy * dy)
    return E


def _blocks(B, K):
    return [B[:, gk * TS:(gk + 1) * TS] for gk in range(K)]


def n_limb(B, K, nl=2):
    """Split [32,32K] into `nl` int8 limbs (each ∈[-127,127], bf16-exact) with a per-gaussian-block scale s[K].
    Reconstruction: (Σ_l 128^l · (A@limb_l)) · s. nl=2 ⇒ ~15-bit, nl=3 ⇒ ~22-bit (tests whether the affine
    ramp's coarse quantization — not just matmul rounding — is what breaks the gate)."""
    s = torch.zeros(K, dtype=torch.double)
    limbs = [torch.zeros(TS, TS * K, dtype=torch.double) for _ in range(nl)]
    span = float(128 ** (nl - 1) * 127)
    for gk in range(K):
        sl = slice(gk * TS, (gk + 1) * TS); blk = B[:, sl]
        sg = blk.abs().max().clamp(min=1e-12) / span; s[gk] = sg
        q = torch.round(blk / sg); rem = q
        for l in range(nl - 1, -1, -1):                       # most-significant first
            base = 128 ** l; d = torch.round(rem / base) if l > 0 else rem
            limbs[l][:, sl] = d; rem = rem - d * base
        assert all(limbs[l].abs().max() <= 127 for l in range(nl))
    return limbs, s


def affine_operands(gx, gy, a, b, c):
    """A [32,32] constant row-index plane; B1/B2 [32,32K] per-gaussian affine coeff blocks (v1,v2)."""
    K = a.numel()
    sa = a.clamp(min=1e-8).sqrt(); m12 = b / sa; m22 = (c - b * b / a).clamp(min=0).sqrt()
    off1 = -(sa * gx + m12 * gy); off2 = -(m22 * gy)
    rows = torch.arange(TS).double()
    A = torch.zeros(TS, TS, dtype=torch.double); A[:, 0] = 1.0; A[:, 1] = rows          # A[i,0]=1, A[i,1]=i
    B1 = torch.zeros(TS, TS * K, dtype=torch.double); B2 = torch.zeros(TS, TS * K, dtype=torch.double)
    j = torch.arange(TS).double()
    for gk in range(K):
        sl = slice(gk * TS, (gk + 1) * TS)
        B1[0, sl] = sa[gk].double() * j + off1[gk].double(); B1[1, sl] = m12[gk].double()   # v1 = sa·j+off1 + i·m12
        B2[0, sl] = off2[gk].double();                       B2[1, sl] = m22[gk].double()   # v2 = off2   + i·m22
    return A, B1, B2


def main():
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    NL = int(sys.argv[2]) if len(sys.argv) > 2 else 2         # limbs per coeff (2 or 3)
    gx, gy, a, b, c = scene(K)
    Eref = golden_exponent(gx, gy, a, b, c)
    A, B1, B2 = affine_operands(gx, gy, a, b, c)

    dev = ttnn.open_device(device_id=0)
    try:
        cfg = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                     math_approx_mode=False, fp32_dest_acc_en=True)

        def T(t, H, Wd):
            return ttnn.from_torch(t.reshape(1, 1, H, Wd), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        # NL-limb int8 split of the non-integer affine coeffs; A holds exact ints {0,1,i≤31}
        L1, s1 = n_limb(B1, K, NL); L2, s2 = n_limb(B2, K, NL)
        tA = T(A, TS, TS)
        # fp32 OUTPUT (silicon correction) so the integer limb accums don't round at bf16 granularity
        mm = lambda x, y: ttnn.to_torch(ttnn.matmul(x, y, compute_kernel_config=cfg, dtype=ttnn.float32)).reshape(TS, TS * K)
        E1 = [mm(tA, T(L1[l], TS, TS * K)) for l in range(NL)]
        E2 = [mm(tA, T(L2[l], TS, TS * K)) for l in range(NL)]
        Edev = torch.empty(K, TS, TS, dtype=torch.double)
        for gk in range(K):
            sl = slice(gk * TS, (gk + 1) * TS)
            V1 = sum((128.0 ** l) * E1[l][:, sl].double() for l in range(NL)) * float(s1[gk])   # reconstruct v1
            V2 = sum((128.0 ** l) * E2[l][:, sl].double() for l in range(NL)) * float(s2[gk])   # reconstruct v2
            Edev[gk] = -0.5 * (V1 * V1 + V2 * V2)

        # exponent-field accuracy (where it matters: near the gaussian, exp(E) not tiny)
        wgt = torch.exp(Eref).clamp(min=1e-6)
        abs_err = (Edev - Eref).abs()
        wl1 = float((abs_err * wgt).sum() / wgt.sum())
        peak_err = float(abs_err[wgt > 0.01].max()) if (wgt > 0.01).any() else 0.0
        # v-plane exactness vs the true affine plane (isolates matmul quality from the -½|v|² step)
        ii, jj = torch.meshgrid(torch.arange(TS), torch.arange(TS), indexing="ij")
        sa = a.clamp(min=1e-8).sqrt(); m12 = b / sa
        v1_true0 = (sa[0].double() * jj.double() + m12[0].double() * ii.double()
                    - (sa[0].double() * gx[0].double() + m12[0].double() * gy[0].double()))
        V1_0 = sum((128.0 ** l) * E1[l][:, :TS].double() for l in range(NL)) * float(s1[0])
        v1_err = float((V1_0 - v1_true0).abs().max())

        print(f"affine-plane exponent (direction B, {NL}-limb int8)  K={K}")
        print(f"  v-plane matmul err (g0, fp32 out): max|Δ|={v1_err:.2e}  (0 ⇒ limb matmul integer-exact)")
        print(f"  exponent field: weighted-L1={wl1:.3e}  peak_err(exp>0.01)={peak_err:.3e}  gate<2e-2")
        ok = peak_err < 2e-2

        tLs = [T(L1[l], TS, TS * K) for l in range(NL)] + [T(L2[l], TS, TS * K) for l in range(NL)]

        def bench(fn, reps=50):
            fn(); ttnn.synchronize_device(dev); t0 = time.perf_counter()
            for _ in range(reps): fn()
            ttnn.synchronize_device(dev); return 1e3 * (time.perf_counter() - t0) / reps
        ms = bench(lambda: [ttnn.matmul(tA, t, compute_kernel_config=cfg, dtype=ttnn.float32) for t in tLs])
        print(f"  timing: {2*NL} batched limb-matmuls (all K) {ms:.3f} ms  -> {'OK' if ok else 'CHECK'}")

        if os.environ.get("TT_STAR") == "1":
            vec = ObjectiveVector(step=0, wall_s=round(ms / 1e3, 5), step_ms=round(ms, 3), n_gauss=K,
                                  psnr=None, watts=read_power_w(), matrix_util=None, eval_err=round(peak_err, 6),
                                  kernel_path={"backward": "intmm"}, tag="intmm:backward(affine,probe)",
                                  stage_ms={"exp_matmul_ms": round(ms, 4)})
            out = os.environ.get("TT_STAR_LOG", "star_log.jsonl")
            log_point(out, vec)
            print(f"  [star] intmm:backward(affine) -> {out}  step_ms={ms:.3f} eval_err={peak_err:.2e} watts={vec.watts}")
        print("AFFINE_OK" if ok else "AFFINE_CHECK")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
