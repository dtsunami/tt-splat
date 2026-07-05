"""BareMetalResidentTrainer — the tt-metal-free device training backend for tt-splat.

This is a drop-in peer of `DeviceResidentTrainer` (server/device_resident.py): same constructor
signature and the same host-loop contract (`.step(cam,gt,mask)->(loss,img)`, mutable `.adam.lr`,
`.N`, `.last_screen`, `.densify(...)`, the anti-NaN attribute surface), so `train_tt.run()` can drive
it unchanged behind `TT_DEVICE_BAREMETAL=1`.

Under the hood it runs the bhtop *bare-metal* heterogeneous flow — **no ttnn, no tt-metal** — over
tt-exalens:
  - Tensix forward  : bhtop.tensix.splat.render_ondevice   (6 MVMUL + 5 SFPU stages)
  - Tensix backward : bhtop.tensix.splat.backward_ondevice  (transpose matmuls + eltwise + reciprocal)
  - x280 optimizer  : kernels/x280/het/opt_step.c            (whiten-backward + un-sort + Adam, resident)
Params + Adam m/v live RESIDENT on the x280 across steps; the host only orchestrates + the loss gradient.
Because exalens (cold-boot) and eager-ttnn cannot co-own the chip, this trainer sets up its OWN exalens
substrate and ignores any ttnn `dev` handle.

⚠️ STAGE 0 (the integration seam). The bare-metal substrate today supports a 2D-Gaussian tile:
K ≤ 16 Gaussians, a single 16×16 tile, flat RGB (no view-dependent SH), and an orthographic identity
projection of `mean.xy` to screen (no camera model). It PROVES the seam + the meta-parameter plumbing
(config LRs/betas flow through the x280 doorbell header each step). The model gaps — on-device camera
projection (extend cb_whiten), SH color, multi-tile binning (x280 counting-sort), densify-resize — are
the staged follow-ons; `.step()` guards and raises a clear error if handed a scene beyond the subset.
"""
import os
import sys
import struct
import time
import math

import numpy as np

# tt-splat depends on the bhtop bare-metal harness; make it importable.
_BHTOP_SRC = os.environ.get("BHTOP_SRC", "/home/starboy/bhtop/src")
if _BHTOP_SRC not in sys.path:
    sys.path.insert(0, _BHTOP_SRC)

TILE = 32          # bhtop matmul tile (2K gaussians must fit: K<=16)
SIZE = 16          # the supported render tile is 16x16
OPT_SRC = os.path.join(_BHTOP_SRC, "bhtop/kernels/x280/het/opt_step.c")

# x280 GDDR layout (mirrors opt_step.c)
G_DOOR, G_DONE = 0x30004000, 0x30004010
G_HDR, G_ORDER, G_GRAD = 0x30005000, 0x30005040, 0x30005100
G_PARAM, G_M, G_V = 0x30005800, 0x30006000, 0x30006400
OPT_MAGIC = 0x4F505421

_fb = lambda x: struct.unpack("<I", struct.pack("<f", float(x)))[0]
_bf = lambda u: struct.unpack("<f", struct.pack("<I", int(u) & 0xFFFFFFFF))[0]
def _np(t):
    """Accept a torch tensor OR a numpy/array-like and return a numpy float64 array."""
    if hasattr(t, "detach"):
        t = t.detach().cpu().numpy()
    return np.asarray(t, np.float64)


class _BareMetalAdam:
    """The DeviceAdam-compatible hyperparameter surface. The actual params + m/v are RESIDENT on the
    x280 (inside opt_step.c); this shim mirrors what the host loop reads/mutates — `lr` (a mutable dict
    the loop rewrites for LR decay) and `t` (the bias-correction step counter). Betas/eps live here too
    and are pushed to the kernel header each step."""
    def __init__(self, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr = dict(lr)          # {"mean","scale","quat","op","sh"}; mutated live by train_tt
        self.b1, self.b2, self.eps = b1, b2, eps
        self.t = 0                  # advanced once per trainer.step()


class BareMetalResidentTrainer:
    # per-Gaussian param slot order in the x280 kernel: gx,gy,a,b,c,op,c0,c1,c2
    _SLOT_LR = ("mean", "mean", "scale", "scale", "scale", "op", "sh", "sh", "sh")

    def __init__(self, dev, P, lr=None, deg=None, lambda_dssim=0.2, sh_interval=0, aa=False):
        # --- contract attributes the host loop reads (anti-NaN surface: we don't implement those guards) ---
        self.deg = int(deg if deg is not None else P.get("deg", 0))
        self.lambda_dssim = float(lambda_dssim or 0.0)
        self.sh_interval = int(sh_interval)
        self.aa = bool(aa)
        self.scale_lo = None           # -> host skips the scale-band log
        self.proj_sanitize = False
        self.skip_on_nan = False
        self.skip_patience = 0
        self._skips = 0
        self.last_screen = None        # pose-opt reads this; None -> pose loop skips (Stage 0)
        self.step_log = [{"total_ms": 0.0}]   # per-step stage timings the dashboard reads ([-1])
        self.profiler = None

        lr = lr or {"mean": .01, "scale": .01, "quat": .01, "op": .02, "sh": .01}
        self.adam = _BareMetalAdam(lr)

        # --- Stage-0 subset guard ---
        self.N = int(P["mean"].shape[0])
        if self.N > 16:
            raise NotImplementedError(
                f"BareMetalResidentTrainer is Stage 0: K<=16 Gaussians, one {SIZE}x{SIZE} tile; got N={self.N}. "
                f"Cap the seed with TT_MAX_POINTS=16 (and TT_SIZE={SIZE}) to try the seam; multi-tile binning "
                "(x280 counting-sort), on-device camera projection + SH are the staged follow-ons "
                "(see tt-splat/docs/BAREMETAL_BACKEND.md).")

        # --- bring up the bare-metal substrate (exalens + x280 + Tensix); ignores the ttnn `dev` ---
        from ttexalens import init_ttexalens
        from bhtop.l2cpu import L2cpu, toolchain as _tc, CODE_ADDR
        from bhtop.tensix.loader import TensixLauncher
        from bhtop.tensix import splat as SP, matmul as MM, sfpu as SF
        self._SP, self._MM, self._SF, self._tc, self._CODE = SP, MM, SF, _tc, CODE_ADDR
        self._ctx = init_ttexalens()
        self._coord = TensixLauncher.at(1, 2, ctx=self._ctx).coord
        self._x = L2cpu(ctx=self._ctx)
        try:
            self._x.bringup(0)          # one-shot per tt-smi -r 0
        except Exception as e:
            if "already released" not in str(e):   # benign: already up. Surface anything else with a hint.
                raise RuntimeError(
                    f"x280 bringup failed: {e}\n"
                    "The bare-metal backend needs `pyluwen` in THIS python env (the ARC/AXI reset access) — "
                    "`pip install pyluwen` if missing — plus a fresh `tt-smi -r 0`, and it must NOT share the "
                    "chip with a concurrent ttnn/--device-resident run (exalens can't co-own the chip).") from e

        # build the Tensix kernels once (forward + backward share these)
        MM.build_for("fp32")
        for op in ("square", "exponential", "log", "log1p", "reciprocal"):
            SF.build_unary(op)
        for op in ("mul", "sub"):
            SF.build_binary(op)

        # --- initial 2D params from the tt-splat P dict (Stage-0 orthographic identity projection) ---
        gs0 = self._params_to_scene(P)
        self._z = [g[9] for g in gs0]                              # fixed depth order (z not trained)
        self.order = sorted(range(self.N), key=lambda i: self._z[i])
        # x280 resident param layout: [gx,gy,a,b,c,op,c0,c1,c2] per Gaussian, ORIGINAL order
        param0 = [[gs0[o][j] for j in range(9)] for o in range(self.N)]
        self._x.wr(0, G_ORDER, [o & 0xFFFFFFFF for o in self.order])
        self._x.wr(0, G_PARAM, [_fb(param0[o][j]) for o in range(self.N) for j in range(9)])
        self._x.wr(0, G_M, [0] * (self.N * 9))
        self._x.wr(0, G_V, [0] * (self.N * 9))
        self._x.wr(0, G_DOOR, [0])
        self._x.wr(0, G_DONE, [0])
        words = _tc.compile_source(OPT_SRC, base=CODE_ADDR, march="rv64gc")
        for _ in range(6):                                         # retry: x280 seize is flaky
            self._x.load(0, 0, words); time.sleep(0.3)
            if self._x.telemetry(0, slots=1, hart=0)[0] == OPT_MAGIC:
                break
        else:
            raise RuntimeError("x280 opt_step did not become resident (tt-smi -r 0 and retry)")

    # ---- param <-> scene mapping (Stage-0 orthographic identity; the x280 camera projection is staged) --
    def _params_to_scene(self, P):
        """tt-splat P dict -> bhtop 2D scene tuples (gx,gy,a,b,c,op,c0,c1,c2,z). mean.xy -> screen (identity),
        exp(scale).xy -> an axis-aligned inverse-covariance, sigmoid(op) -> opacity, SH DC -> flat RGB."""
        mean = _np(P["mean"])
        scale = _np(P["scale"])
        op = _np(P["op"]).reshape(-1)
        sh = _np(P["sh"])                                          # [N,K,3]; DC = band 0
        gs = []
        for i in range(self.N):
            gx, gy = float(mean[i, 0]), float(mean[i, 1])
            z = float(mean[i, 2]) if mean.shape[1] > 2 else 0.0
            sx = math.exp(float(scale[i, 0])); sy = math.exp(float(scale[i, 1]))
            a = 1.0 / max(sx * sx, 1e-6); c = 1.0 / max(sy * sy, 1e-6); b = 0.0   # axis-aligned Sigma^-1
            opv = 1.0 / (1.0 + math.exp(-float(op[i])))                          # sigmoid(logit)
            dc = sh[i, 0]
            col = [float(min(1.0, max(0.0, x))) for x in (dc[0], dc[1], dc[2])]
            gs.append((gx, gy, a, b, c, opv, col[0], col[1], col[2], z))
        return gs

    def _header(self, step):
        a = self.adam
        lr9 = [float(a.lr.get(self._SLOT_LR[j], 0.0)) for j in range(9)]
        bc1 = 1.0 / (1.0 - a.b1 ** step); bc2 = 1.0 / (1.0 - a.b2 ** step)
        return [self.N, step, _fb(bc1), _fb(bc2), _fb(a.b1), _fb(a.b2), _fb(a.eps)] + [_fb(x) for x in lr9]

    def _scene_from_x280(self):
        pw = self._x.rdn(0, G_PARAM, self.N * 9)
        return [tuple(_bf(pw[o * 9 + j]) for j in range(9)) + (self._z[o],) for o in range(self.N)]

    # ---- the training step: Tensix fwd -> host loss-grad -> Tensix bwd -> x280 Adam -------------------
    def step(self, cam, gt, mask=None):
        """One fully-on-device step. Returns (loss: float, img: np.float32 [SIZE,SIZE,3]).
        Stage 0: `cam` is unused (orthographic identity); `gt` is resampled to the SIZE×SIZE tile."""
        SP = self._SP
        _c = time.perf_counter; _t0 = _c()
        gs = self._scene_from_x280()                               # B: (x280 projection lands here)
        _tB = _c()
        fwd = SP.render_ondevice(self._coord, ctx=self._ctx, k=self.N, size=SIZE, gs=gs,
                                 order=self.order, prebuilt=True, verbose=False)
        rgb = fwd["rgb"]                                            # [SIZE*SIZE][3]
        _tR = _c()
        tgt = self._resample_gt(gt)                                 # [SIZE*SIZE][3]
        P = SIZE * SIZE
        mse = sum((rgb[p][ch] - tgt[p][ch]) ** 2 for p in range(P) for ch in range(3)) / (P * 3)
        dLdC = [[2.0 * (rgb[p][ch] - tgt[p][ch]) / (P * 3) for ch in range(3)] for p in range(P)]
        _tL = _c()

        bw = SP.backward_ondevice(self._coord, fwd, dLdC, ctx=self._ctx, prebuilt=True, verbose=False)
        dLdpsi, dLdop, dLdcol = bw["dLdpsi"], bw["dLdop"], bw["dLdcolor"]     # sorted order
        gradin = []
        for i in range(self.N):
            gradin.append([dLdpsi[0][2 * i], dLdpsi[1][2 * i], dLdpsi[2][2 * i],
                           dLdpsi[1][2 * i + 1], dLdpsi[2][2 * i + 1],
                           dLdop[i], dLdcol[i][0], dLdcol[i][1], dLdcol[i][2]])
        _tA = _c()

        self.adam.t += 1
        self._x.wr(0, G_GRAD, [_fb(gradin[i][j]) for i in range(self.N) for j in range(9)])
        self._x.wr(0, G_HDR, self._header(self.adam.t))            # pushes lr[9] + betas (config-plumbed)
        self._x.wr(0, G_DOOR, [self.adam.t])                       # ring the x280
        for _ in range(80):
            if self._x.rd(0, G_DONE) == self.adam.t:
                break
            time.sleep(0.02)
        _tC = _c()
        # per-stage wall (ms) in the resident-path schema the dashboard renders (B/raster/loss/A/C/step).
        # B=projection (host orthographic today ~0; the x280 camera projection will land here); D (proj
        # backward) folds into C on the x280. bin/raster are single-tile until the multi-tile rasterizer.
        ms = lambda a, b: round((b - a) * 1e3, 2)
        self.step_log = [{"B": ms(_t0, _tB), "raster": ms(_tB, _tR), "loss": ms(_tR, _tL),
                          "A": ms(_tL, _tA), "C": ms(_tA, _tC), "step": ms(_t0, _tC)}]

        img = np.asarray(rgb, np.float32).reshape(SIZE, SIZE, 3)
        # upsample the tile render to the gt resolution so the dashboard (r vs gt) shapes match
        gh, gw = self._gt_hw(gt)
        if (gh, gw) != (SIZE, SIZE):
            ys = (np.arange(gh) * SIZE / gh).astype(int); xs = (np.arange(gw) * SIZE / gw).astype(int)
            img = img[np.ix_(ys, xs)]
        return float(mse), np.clip(img, 0.0, 1.0)

    @staticmethod
    def _gt_hw(gt):
        s = gt.shape if hasattr(gt, "shape") else np.asarray(gt).shape
        return int(s[0]), int(s[1])

    def _resample_gt(self, gt):
        g = gt.detach().cpu().numpy() if hasattr(gt, "detach") else np.asarray(gt)
        g = g.astype(np.float64)
        if g.shape[:2] != (SIZE, SIZE):                            # nearest-neighbour resample to the tile
            ys = (np.arange(SIZE) * g.shape[0] / SIZE).astype(int)
            xs = (np.arange(SIZE) * g.shape[1] / SIZE).astype(int)
            g = g[np.ix_(ys, xs)]
        return [[float(g[y, x, ch]) for ch in range(3)] for y in range(SIZE) for x in range(SIZE)]

    # ---- structural edits (Stage 0: fixed N — realloc + momentum-preserving resize is the staged gap) --
    def densify(self, grad_threshold=0.0, n_max=0, **kw):
        return {"clone": 0, "split": 0, "prune": 0, "n_before": self.N, "n_after": self.N,
                "reason": "baremetal Stage 0: fixed N (densify-resize is the staged follow-on)"}

    def prune(self, *a, **kw):
        return self.N

    def cull(self, *a, **kw):
        return self.N

    def spawn(self, *a, **kw):
        return self.N

    def reset_opacities(self, *a, **kw):
        pass

    def clamp_scale(self, *a, **kw):
        pass

    def set_lr(self, factor=1.0):
        for k in self.adam.lr:
            self.adam.lr[k] *= float(factor)

    def report(self):
        return (f"bare-metal het (Tensix fwd+bwd + x280 Adam, no ttnn), N={self.N}, "
                f"{self.adam.t} steps, Stage 0 (K<=16, {SIZE}x{SIZE})")

    def params_host(self):
        """Trained params back to the tt-splat P-shape dict (torch tensors when torch is present, else
        numpy — the standalone bhtop-venv test has no torch; tt-splat's env does, for _write_ply/isfinite)."""
        gs = self._scene_from_x280()
        mean = np.array([[g[0], g[1], self._z[i]] for i, g in enumerate(gs)], np.float64)
        scale = np.array([[math.log(1.0 / math.sqrt(max(g[2], 1e-6))),
                           math.log(1.0 / math.sqrt(max(g[4], 1e-6))), 0.0] for g in gs], np.float64)
        quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (self.N, 1))
        op = np.array([math.log(g[5] / max(1.0 - g[5], 1e-6)) for g in gs], np.float64)
        sh = np.zeros((self.N, 1, 3), np.float64)
        for i, g in enumerate(gs):
            sh[i, 0] = [g[6], g[7], g[8]]
        out = {"mean": mean, "scale": scale, "quat": quat, "op": op, "sh": sh, "deg": self.deg}
        try:
            import torch
            out = {k: (torch.from_numpy(v).double() if isinstance(v, np.ndarray) else v) for k, v in out.items()}
        except Exception:
            pass
        return out

    def close(self):
        pass
