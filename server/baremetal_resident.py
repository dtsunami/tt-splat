"""BareMetalResidentTrainer — the tt-metal-free device training backend for tt-splat.

Drop-in peer of `DeviceResidentTrainer`: same constructor + host-loop contract
(`.step(cam,gt,mask)->(loss,img)`, mutable `.adam.lr`, `.N`, `.densify(...)`, the anti-NaN attribute
surface), so `train_tt.run()` drives it unchanged behind `TT_DEVICE_BAREMETAL=1`.

Under the hood it runs the bhtop x280-ORCHESTRATED, MULTI-HART, fully-on-device fused flow — **no ttnn,
no tt-metal** — over tt-exalens (bhtop.het.grid_engine.HetGridEngine):
  - real pinhole camera projection + whitening + Adam on the x280 (het_x280.c, 4 harts)
  - Tensix render (resident_train_perf) fwd+bwd across a grid of RIGHT-NUMA workers, driven by resident
    BRISC conductors; the x280 orchestrates the whole batch per doorbell (cmd9), host issues doorbells +
    reads a scalar loss. Params + Adam m/v live RESIDENT in GDDR across steps.

STAGE 1 (grid): N>16 (multi-tile grid), real camera per view, rectangular IMGW×IMGH, flat RGB (DC-only SH).
Requires a clean chip (run `tt-smi -r 0` before launch); exalens cannot co-own the chip with eager ttnn.
Model gaps still staged: view-dependent SH bands, densify-resize (fixed N), on-device display render.
"""
import os
import sys
import struct
import time
import math

import numpy as np


# bhtop is pip-installed (editable); goldens are now in bhtop.goldens.


_fb = lambda x: struct.unpack("<I", struct.pack("<f", float(x)))[0]
_bf = lambda u: struct.unpack("<f", struct.pack("<I", int(u) & 0xFFFFFFFF))[0]
def _np(t):
    if hasattr(t, "detach"):
        t = t.detach().cpu().numpy()
    return np.asarray(t, np.float64)


class _BareMetalAdam:
    """DeviceAdam-compatible hyperparameter surface. Params + m/v are RESIDENT on the x280; this mirrors
    what the host loop reads/mutates — `lr` (mutable dict, rewritten for LR decay) + `t` (step counter)."""
    def __init__(self, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr = dict(lr)          # {"mean","scale","quat","op","sh"}; mutated live by train_tt
        self.b1, self.b2, self.eps = b1, b2, eps
        self.t = 0


class BareMetalResidentTrainer:
    # het's 14 params -> which adam.lr slot each uses (mean×3, scale×3, quat×4, opacity, color×3)
    _SLOT_LR = ["mean", "mean", "mean", "scale", "scale", "scale",
                "quat", "quat", "quat", "quat", "op", "sh", "sh", "sh"]

    def __init__(self, dev, P, lr=None, deg=None, lambda_dssim=0.2, sh_interval=0, aa=False):
        self.deg = int(deg if deg is not None else P.get("deg", 0))
        self.lambda_dssim = float(lambda_dssim or 0.0)
        self.sh_interval = int(sh_interval)
        self.aa = bool(aa)
        # contract attribute surface (anti-NaN / dashboard / pose-opt)
        self.scale_lo = None
        self.proj_sanitize = False
        self.skip_on_nan = False
        self.skip_patience = 0
        self._skips = 0
        self.last_screen = None                 # W5 pose-opt: engine.read_screen() fills this when want_screen
        self.want_screen = os.environ.get("TT_POSE_OPT", "0") == "1"   # train_tt drives this = (pose is not None)
        self.step_log = [{"total_ms": 0.0}]
        self.profiler = None
        self.adam = _BareMetalAdam(lr or {"mean": 1e-3, "scale": 5e-3, "quat": 1e-3, "op": 5e-2, "sh": 2.5e-3})
        self.N = int(P["mean"].shape[0])
        self._P14 = self._P_to_14(P)            # [N,14] host copy (mean, scale_log, quat, opacity, color)
        self._engine = None                     # lazy boot on first step (needs the target resolution)
        self._imgw = self._imgh = None
        self._W = int(os.environ.get("TT_BM_WORKERS", "6"))
        self._NH = int(os.environ.get("TT_BM_HARTS", "4"))
        print(f"BareMetalResidentTrainer (grid): N={self.N}, W={self._W} workers, NH={self._NH} x280 harts — "
              f"engine boots on first step (sized to the target). Params resident in GDDR.")

    # ---- tt-splat P dict <-> het [N,14] (mean, scale_log, quat wxyz, opacity[0,1], color[0,1]) --------
    def _P_to_14(self, P):
        mean = _np(P["mean"]).reshape(self.N, 3)
        scale = _np(P["scale"]).reshape(self.N, 3)
        quat = _np(P["quat"]).reshape(self.N, 4)
        op = _np(P["op"]).reshape(-1)
        sh = _np(P["sh"]).reshape(self.N, -1, 3)
        opacity = 1.0 / (1.0 + np.exp(-op))                          # sigmoid(logit) -> [0,1]
        color = np.clip(sh[:, 0], 0.0, 1.0)                          # DC band -> flat RGB
        return np.concatenate([mean, scale, quat, opacity[:, None], color], 1).astype(np.float64)

    def _ensure(self, gt):
        if self._engine is not None:
            return
        from bhtop.het.grid_engine import HetGridEngine
        h, w = self._gt_hw(gt)
        self._imgh = max(16, int(round(h / 16.0)) * 16)          # nearest 16 (don't crop the scene)
        self._imgw = max(16, int(round(w / 16.0)) * 16)
        self._engine = HetGridEngine(self.N, self._imgw, self._imgh, W=self._W, NH=self._NH)
        self._engine.set_params(self._P14)
        print(f"[bare-metal grid] engine up: {self.N} Gaussians, {self._imgw}x{self._imgh} "
              f"({self._engine.ntx}x{self._engine.nty} tiles), {self._engine.W} workers, NH={self._NH}")

    # ---- the training step ----------------------------------------------------------------------------
    def step(self, cam, gt, mask=None):
        self._ensure(gt)
        _c = time.perf_counter
        t0 = _c()
        cam16 = self._cam16(cam)
        tgt = self._resample_gt(gt, self._imgw, self._imgh)
        lr14 = [float(self.adam.lr.get(self._SLOT_LR[j], 0.0)) for j in range(14)]
        self.adam.t += 1
        loss, ntiles = self._engine.step(cam16, tgt, lr14, self.adam.t)
        dt = _c() - t0
        if self.want_screen:                                     # W5 pose-opt: reconstruct last_screen from GDDR
            try:
                self.last_screen = self._engine.read_screen()
            except Exception:
                self.last_screen = None
        # per-Pixel MSE for the dashboard (engine returns SSE over occupied tiles)
        px = self._imgw * self._imgh * 3
        mse = float(loss) / max(px, 1)
        # W2: fold the engine's per-stage wall (gt upload / x280 projection / on-device bin+dispatch+render
        # / Adam) into step_log so the dashboard's stage-timing panel shows where the step time goes.
        stages = {k: round(float(v) * 1e3, 2) for k, v in getattr(self._engine, "last_timing", {}).items()}
        self.step_log = [{"step": round(dt * 1e3, 2), "tiles": int(ntiles), "sse": float(loss), **stages}]
        img = self._preview(cam)                                 # [imgh,imgw,3]
        gh, gw = self._gt_hw(gt)                                 # resize preview to the gt shape (dashboard r vs g)
        if img.shape[:2] != (gh, gw):
            ys = (np.arange(gh) * img.shape[0] / gh).astype(int)
            xs = (np.arange(gw) * img.shape[1] / gw).astype(int)
            img = img[np.ix_(ys, xs)]
        return mse, img

    def _cam16(self, cam):
        Rv = _np(cam[0]).reshape(-1)
        tv = _np(cam[1]).reshape(-1)
        return list(Rv) + list(tv) + [float(cam[2]), float(cam[3]), float(cam[4]), float(cam[5])]

    @staticmethod
    def _gt_hw(gt):
        s = gt.shape if hasattr(gt, "shape") else np.asarray(gt).shape
        return int(s[0]), int(s[1])

    def _resample_gt(self, gt, w, h):
        g = _np(gt)
        if g.shape[:2] != (h, w):
            ys = (np.arange(h) * g.shape[0] / h).astype(int)
            xs = (np.arange(w) * g.shape[1] / w).astype(int)
            g = g[np.ix_(ys, xs)]
        return g.reshape(-1).astype(np.float64)                      # [h*w*3] in (y,x,ch) order

    def _preview(self, cam):
        """Host alpha-composite of the current params under `cam` for the dashboard Render panel (display
        only — NOT on the training path). Falls back to a blank frame on any error."""
        try:
            from bhtop.goldens import gap1_proj_golden as PG
            p = self._engine.read_params()
            Rv = _np(cam[0]).reshape(3, 3); tv = _np(cam[1]).reshape(3)
            fx, fy, cx, cy = float(cam[2]), float(cam[3]), float(cam[4]), float(cam[5])
            W, H = self._imgw, self._imgh
            C = np.zeros((H, W, 3)); Tr = np.ones((H, W))
            gs = []
            for o in range(self.N):
                u, v, dep, a, b, c, _ = PG.project_forward(p[o, :3], p[o, 3:6], p[o, 6:10], Rv, tv, fx, fy, cx, cy)
                if dep <= 0.2:
                    continue
                gs.append((u, v, a, b, c, float(p[o, 10]), p[o, 11:14], dep))
            for g in sorted(gs, key=lambda z: z[7]):
                u, v, a, b, c, op, col, _ = g
                det = a * c - b * b
                if det <= 0:
                    continue
                ex = 3.0 * math.sqrt(max(c / det, 1e-9)); ey = 3.0 * math.sqrt(max(a / det, 1e-9))
                x0, x1 = max(0, int(u - ex)), min(W, int(u + ex) + 1)
                y0, y1 = max(0, int(v - ey)), min(H, int(v + ey) + 1)
                if x1 <= x0 or y1 <= y0:
                    continue
                dx = np.arange(x0, x1) - u; dy = np.arange(y0, y1) - v
                E = -0.5 * (a * dx[None, :] ** 2 + 2 * b * dx[None, :] * dy[:, None] + c * dy[:, None] ** 2)
                al = np.clip(op * np.exp(np.clip(E, -60, 0)), 0, 0.99); wgt = Tr[y0:y1, x0:x1] * al
                C[y0:y1, x0:x1] += wgt[..., None] * np.asarray(col, float); Tr[y0:y1, x0:x1] *= (1 - al)
            return np.clip(C, 0.0, 1.0).astype(np.float32)
        except Exception:
            return np.zeros((self._imgh or 16, self._imgw or 16, 3), np.float32)

    def params_host(self):
        p = self._engine.read_params() if self._engine is not None else self._P14
        mean = np.ascontiguousarray(p[:, 0:3]); scale = np.ascontiguousarray(p[:, 3:6])
        quat = np.ascontiguousarray(p[:, 6:10])
        opacity = np.clip(p[:, 10], 1e-4, 1 - 1e-4)
        op_logit = np.log(opacity / (1.0 - opacity))
        sh = np.ascontiguousarray(p[:, 11:14])[:, None, :]           # [N,1,3] DC only
        out = {"mean": mean, "scale": scale, "quat": quat, "op": op_logit, "sh": sh, "deg": self.deg}
        try:
            import torch
            out = {k: (torch.from_numpy(v).double() if isinstance(v, np.ndarray) else v) for k, v in out.items()}
        except Exception:
            pass
        return out

    # ---- structural edits (Stage 1: fixed N; grid handles N>16, densify-resize is the next gap) --------
    def densify(self, *a, **k):
        return {"clone": 0, "split": 0, "prune": 0, "n_before": self.N, "n_after": self.N,
                "reason": "bare-metal grid Stage 1: fixed N (momentum-preserving resize is the staged follow-on)"}

    def prune(self, *a, **k): return self.N
    def cull(self, *a, **k): return self.N
    def spawn(self, *a, **k): return self.N
    def reset_opacities(self, *a, **k): pass
    def clamp_scale(self, *a, **k): pass

    def set_lr(self, factor=1.0):
        for k in self.adam.lr:
            self.adam.lr[k] *= float(factor)

    def report(self):
        wh = f"{self._imgw}x{self._imgh}" if self._imgw else "?"
        return (f"bare-metal het GRID (Tensix render + x280 multi-hart Adam, no ttnn), N={self.N}, "
                f"{self.adam.t} steps, {wh}, {self._W} workers, NH={self._NH}")

    def close(self):
        pass
