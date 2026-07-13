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


def map_stage_timings(last_timing, step_ms):
    """Map the bhtop het engine's native per-stage wall (seconds) onto the dashboard's canonical stage schema
    (device_resident.py / training.html updateStages): B/bin/raster/loss/A/D/C/step, in ms. Without this every
    named bar reads 0.0 because the engine emits gt_up/proj/orch10/o_bin/o_prod/o_rend/o_cons/adam instead.

    The baremetal pipeline FUSES differently than ttnn, so the mapping is approximate-but-honest:
      B      = proj                     (x280 cmd2: project + whiten, fwd)
      bin    = o_bin | pub_bin          (tile bin/sort — device cmd10, or host-bin fallback)
      raster = o_prod + o_rend | orch10 | batch  (produce operands + Tensix render; the resident kernel does
               raster FWD+BWD together, so raster's backward half can't be split out)
      A      = o_cons                   (x280 consume: grad detilize + scatter-add + dLdcolor MAC)
      D      = 0                        (project-bwd is FUSED into Adam on the x280 -> its time lives in C)
      C      = adam                     (x280 cmd1: merge gacc + project-bwd + Adam)
      loss   = step - sum(device stages)  (host glue: gt upload + host preview render — fills the bar to `step`)
    """
    _ms = lambda k: round(float(last_timing.get(k, 0.0)) * 1e3, 2)
    osplit = _ms("o_bin") + _ms("o_prod") + _ms("o_rend") + _ms("o_cons")
    if osplit > 0:                                   # cmd10 device telemetry (TT_ONDEV_ORCH): real bin/prod/cons split
        bin_ms, raster_ms, a_ms = _ms("o_bin"), _ms("o_prod") + _ms("o_rend"), _ms("o_cons")
    else:                                            # fallback: orch10 (device) or batch (host-bin) unsplit -> raster
        bin_ms, raster_ms, a_ms = _ms("pub_bin"), _ms("orch10") + _ms("batch"), 0.0
    B_ms, C_ms = _ms("proj"), _ms("adam")
    host = max(0.0, round(step_ms - (B_ms + bin_ms + raster_ms + a_ms + C_ms), 2))
    return {"B": B_ms, "bin": bin_ms, "raster": raster_ms, "loss": host,
            "A": a_ms, "D": 0.0, "C": C_ms, "step": round(float(step_ms), 2)}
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
        # Configurable objective — TT_LOSS = l2 (baked SSE default) | l1 (on-device sign seed) | l1_dssim.
        # Phase 1 runs L1/L2 fully on-device; l1_dssim's non-local D-SSIM term is Phase 2 (host, 1-step-lagged),
        # so it clamps to L1 here. Reporting (host mse/l1/psnr in train_tt) is objective-agnostic either way.
        from loss import _norm_loss_type
        self.loss_type = self._bm_loss(_norm_loss_type(os.environ.get("TT_LOSS", "l2"), self.lambda_dssim))
        # contract attribute surface (anti-NaN / dashboard / pose-opt)
        self.scale_lo = None
        self.proj_sanitize = False
        self.skip_on_nan = False
        self.skip_patience = 0
        self._skips = 0
        self.last_screen = None                 # W5 pose-opt: engine.read_screen() fills this when want_screen
        self.want_screen = os.environ.get("TT_POSE_OPT", "0") == "1"   # train_tt drives this = (pose is not None)
        self.want_preview = True                # train_tt sets per step; False => skip the host preview render
        self._last_img = None                   # last computed preview (returned on non-refresh steps)
        self.view_idx = None                    # train_tt sets per step; enables resident-view gt upload (upload once)
        self._uploaded_views = set()            # which view indices are already resident in the GDDR bank
        # RESIDENT VIEWS default OFF: the GDDR bank layout can't hold V full-res images (TGT_BANK 0x66M sits only
        # 32 MB below the DESC/GCOMPACT banks, but a 1600px view is ~20 MB — a few views clobber them). Needs a
        # layout redesign + silicon A/B before it's safe. Until then, per-step gt upload (validated) is the default.
        self.resident_views = os.environ.get("TT_BM_RESIDENT_VIEWS", "0") == "1"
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

    # het loss_mode word: 0=L2 (C-gt), 1=L1 (sign(C-gt)), 2=l1_dssim (Phase 2). Must match resident_train_perf.cpp.
    _LOSS_MODE = {"l2": 0, "l1": 1, "l1_dssim": 2}

    @staticmethod
    def _bm_loss(lt):
        """Clamp to what the bare-metal device optimizes today (Phase 1: L1/L2 on-device; l1_dssim's D-SSIM
        term is the Phase-2 host add-on, so it runs as L1 for now — meta records the effective 'l1')."""
        if lt == "l1_dssim":
            print("  [bare-metal] l1_dssim: device runs the L1 part now (D-SSIM term is Phase 2) -> objective = l1", flush=True)
            return "l1"
        return lt

    def set_loss(self, loss_type=None, lambda_dssim=None):
        """Hot-swap the objective live (mirrors device_resident.set_loss). Maps loss_type -> the device
        loss_mode word on the resident workers; the kernel picks it up next ring. Host reporting is unaffected."""
        from loss import _norm_loss_type
        if lambda_dssim is not None:
            self.lambda_dssim = float(lambda_dssim)
        if loss_type is not None:
            self.loss_type = self._bm_loss(_norm_loss_type(loss_type, self.lambda_dssim))
        mode = self._LOSS_MODE[self.loss_type]
        if self._engine is not None:
            self._engine.set_loss(mode)
        print(f"  [bare-metal] loss -> {self.loss_type} (mode {mode})", flush=True)
        return {"loss_type": self.loss_type, "lambda_dssim": self.lambda_dssim}

    # ---- tt-splat P dict <-> het [N,14] (mean, scale_log, quat wxyz, opacity[0,1], color[0,1]) --------
    def _P_to_14(self, P):
        mean = _np(P["mean"]).reshape(-1, 3); n = mean.shape[0]      # infer N (survives densify-resize)
        scale = _np(P["scale"]).reshape(n, 3)
        quat = _np(P["quat"]).reshape(n, 4)
        op = _np(P["op"]).reshape(-1)
        sh = _np(P["sh"]).reshape(n, -1, 3)
        opacity = 1.0 / (1.0 + np.exp(-op))                          # sigmoid(logit) -> [0,1]
        color = np.clip(sh[:, 0], 0.0, 1.0)                          # DC band -> flat RGB
        return np.concatenate([mean, scale, quat, opacity[:, None], color], 1).astype(np.float64)

    def _ensure(self, gt):
        if self._engine is not None:
            return
        # Distribute produce + consume onto the worker grid by DEFAULT under --device-baremetal (both validated
        # bit-close on silicon and a big win: consume ~5088->144ms, step ~11.7->5.2s on the real scene). setdefault
        # => an explicit TT_BM_WPRODUCE/TT_BM_WCONSUME=0 still overrides. wcons builds on wprod (conductor gets K
        # from the produce descriptor), so keep them coupled: if produce is off, turn consume off too.
        os.environ.setdefault("TT_BM_WPRODUCE", "1")
        os.environ.setdefault("TT_BM_WCONSUME", "1")
        if os.environ.get("TT_BM_WPRODUCE") != "1":
            os.environ["TT_BM_WCONSUME"] = "0"
        # OVERCLOCK, default ON (Dan: "leave it on"). NOTE the A/B (1750 vs 2400, 2026-07-08): the x280 stages
        # (bin/proj/adam) are GDDR-memory-LATENCY-bound, so 2400 vs 1750 is only ~1.5% on training today — but left
        # on (headroom for when the memory-latency stages get the cached-alias/locality fix, then core clock matters).
        # The REAL render lever is AICLK: opt in with TT_BM_PERF_BUSY=1 -> GO_BUSY 800->1350 (1.69x on render-wait,
        # the biggest stage). grid_engine._apply_oc runs when any of TT_BM_PERF_BUSY/TT_BM_X280_MHZ/TT_BM_VCORE_MV set.
        os.environ.setdefault("TT_BM_X280_MHZ", "2400")
        os.environ.setdefault("TT_BM_VCORE_MV", "900")
        # NoC-pacing: drain each hart's GDDR store buffer every N Gaussians so the 4 harts can't flood+wedge the
        # shared L2CPU tile NIU (the reproducible cmd2/proj NoC hang). pace=1 eliminates it at FULL NH=4 speed
        # (proj/adam unchanged — the drain overlaps the already NoC-bound loop). 0 => off (reproduces the wedge).
        os.environ.setdefault("TT_BM_NOCPACE", "1")
        os.environ.setdefault("TT_BM_PERF_BUSY", "1")   # AICLK OC: GO_BUSY -> aiclk 800->1350 (render ~870->~500ms, 1.69x). 0=off
        os.environ["TT_BM_LOSS_MODE"] = str(self._LOSS_MODE[self.loss_type])   # boot-init the seam word to our objective
        from bhtop.het.grid_engine import HetGridEngine
        h, w = self._gt_hw(gt)
        self._imgh = max(16, int(round(h / 16.0)) * 16)          # nearest 16 (don't crop the scene)
        self._imgw = max(16, int(round(w / 16.0)) * 16)
        self._engine = HetGridEngine(self.N, self._imgw, self._imgh, W=self._W, NH=self._NH)
        self._engine.set_params(self._P14)
        self._engine.set_loss(self._LOSS_MODE[self.loss_type])   # explicit post-boot write (survives env races)
        print(f"  [bare-metal] training objective: {self.loss_type} (loss_mode {self._LOSS_MODE[self.loss_type]})")
        print(f"[bare-metal grid] engine up: {self.N} Gaussians, {self._imgw}x{self._imgh} "
              f"({self._engine.ntx}x{self._engine.nty} tiles), {self._engine.W} workers, NH={self._NH}, "
              f"nocpace={getattr(self._engine, 'nocpace', '?')}, autorecover={os.environ.get('TT_BM_AUTORECOVER','1')}")

    # ---- the training step ----------------------------------------------------------------------------
    def step(self, cam, gt, mask=None):
        self._ensure(gt)
        _c = time.perf_counter
        t0 = _c()
        cam16 = self._cam16(cam)
        lr14 = [float(self.adam.lr.get(self._SLOT_LR[j], 0.0)) for j in range(14)]
        self.adam.t += 1
        _fs = int(os.environ.get("TT_BM_FAULT_STEP", "0"))       # auto-recover self-test: raise a wedge-like error once
        if _fs and self.adam.t == _fs:
            os.environ["TT_BM_FAULT_STEP"] = "0"                 # one-shot -> the run continues after recovery fires
            from ttexalens.exceptions import TimeoutDeviceRegisterError as _TDRE
            class _FC: x, y, core_type = 0, 0, "L2CPU"           # coord-like so the exception's __str__ works
            raise _TDRE(0, _FC(), 0x30004010, 4, True, 0.05)     # REAL wedge type (BaseException) — exercises the actual catch path
        # RESIDENT VIEWS: with a stable per-view index (train_tt sets self.view_idx), upload each gt ONCE to the
        # engine's resident bank; thereafter step(view_idx=v) points IMG_BASE at it (1-word write) — no per-step
        # gt resample or upload (the ~1.9s host bar). First sight of a view still resamples+uploads.
        t_resample = 0.0
        vi = self.view_idx if self.resident_views else None   # gated OFF by default -> per-step gt upload (validated)
        if vi is not None and vi in self._uploaded_views:
            loss, ntiles = self._engine.step(cam16, None, lr14, self.adam.t, view_idx=vi)   # resident: tgt ignored
        else:
            _tr = _c(); tgt = self._resample_gt(gt, self._imgw, self._imgh); t_resample = _c() - _tr
            if vi is not None:
                self._engine.set_view(vi, tgt.reshape(self._imgh, self._imgw, 3))
                self._uploaded_views.add(vi)
            loss, ntiles = self._engine.step(cam16, tgt, lr14, self.adam.t, view_idx=vi)
        dt = _c() - t0
        t_screen = 0.0
        if self.want_screen:                                     # W5 pose-opt: reconstruct last_screen from GDDR
            _ts = _c()
            try: self.last_screen = self._engine.read_screen()
            except Exception: self.last_screen = None
            t_screen = _c() - _ts
        # per-Pixel MSE for the dashboard (engine returns SSE over occupied tiles)
        px = self._imgw * self._imgh * 3
        mse = float(loss) / max(px, 1)
        # W2: fold the engine's per-stage wall into step_log using the dashboard's canonical stage schema
        # (else every named bar reads 0.0 — the engine's native keys don't match training.html).
        stage = map_stage_timings(getattr(self._engine, "last_timing", {}), round(dt * 1e3, 2))
        self.step_log = [{**stage, "tiles": int(ntiles), "sse": float(loss)}]
        # The dashboard preview re-renders all N Gaussians on the HOST — skip it on non-refresh steps (train_tt
        # sets want_preview only when it'll actually push an image); return the last one so the contract holds.
        t_prev = 0.0; _fresh = False
        if not self.want_preview and self._last_img is not None:
            img = self._last_img
        else:
            _tp = _c(); img = self._preview(cam)                 # [imgh,imgw,3]
            gh, gw = self._gt_hw(gt)                             # resize preview to the gt shape (dashboard r vs g)
            if img.shape[:2] != (gh, gw):
                ys = (np.arange(gh) * img.shape[0] / gh).astype(int)
                xs = (np.arange(gw) * img.shape[1] / gw).astype(int)
                img = img[np.ix_(ys, xs)]
            self._last_img = img; t_prev = _c() - _tp; _fresh = True
        # TRUE per-phase breakdown (TT_BM_PHASE=1) — unambiguous, so we stop guessing where the step goes. The
        # dashboard "host" bar lumps the on-DEVICE bin (o_bin) with host glue; this splits every phase out.
        if os.environ.get("TT_BM_PHASE") == "1":
            lt = getattr(self._engine, "last_timing", {}); g = lambda k: float(lt.get(k, 0.0)) * 1e3
            wall = (dt + t_screen + t_prev) * 1e3
            print(f"[phase] wall {wall:6.0f}ms = resample {t_resample*1e3:5.0f} + gt_up {g('gt_up'):5.0f} + "
                  f"proj {g('proj'):5.0f} + orch10 {g('orch10'):6.0f}[bin {g('o_bin'):5.0f} prod {g('o_prod'):5.0f} "
                  f"rend {g('o_rend'):5.0f} cons {g('o_cons'):5.0f}] + adam {g('adam'):5.0f} + "
                  f"screen {t_screen*1e3:4.0f} + preview {t_prev*1e3:5.0f}", flush=True)
        # For non-L2 objectives the device SSE (Σ sign(r)² ≈ pixel count) isn't the loss, and the conductor
        # flushes NaN→0 so it can't signal divergence. When we rendered a FRESH preview, report the HOST
        # objective instead so the loss curve is meaningful AND train_tt's finite-guard sees a diverged render.
        if self.loss_type != "l2" and _fresh:
            _gtn = _np(gt)
            if _gtn.shape == img.shape:
                mse = float(np.abs(img - _gtn).mean())   # L1 (the device objective; l1_dssim's D-SSIM term is Phase 2)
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

    def snapshot_state(self):
        """Host param snapshot for wedge auto-recovery — call ONLY when the card is healthy (reads GDDR).
        Params only (Adam moments reset on recover; they re-warm in a few steps). None if no engine yet."""
        if self._engine is None:
            return None
        return {"p14": np.ascontiguousarray(self._engine.read_params()), "t": int(self.adam.t), "N": int(self.N)}

    def recover_from_wedge(self, snap, gt):
        """Card wedged (catchable NoC hang, host alive). Reset it, rebuild the engine, re-upload the last healthy
        host snapshot. Blocks ~1 min (tt-smi -r 0 + re-bringup). A wedged card can't be read, so we roll back to
        `snap` (losing only the steps since it); snap=None falls back to the initial params. Returns the step to
        resume from (snap's implied step is the caller's concern — params are what matter)."""
        import subprocess, time as _t
        if snap is not None:
            self._P14 = np.ascontiguousarray(snap["p14"]); self.N = int(snap["N"]); self.adam.t = int(snap["t"])
        last_err = None
        for attempt in range(1, 5):                           # RETRY: a 2nd/3rd tt-smi -r 0 often revives a board the 1st doesn't
            self._engine = None; self._uploaded_views = set() # drop the dead engine (+ its exalens/device handles)
            print(f"[bare-metal auto-recover] NoC wedge — reset+rebuild attempt {attempt}/4 (tt-smi -r 0)", flush=True)
            try:
                subprocess.run(["tt-smi", "-r", "0"], timeout=180, capture_output=True)
            except Exception as e:                            # noqa: BLE001
                print(f"[bare-metal auto-recover] tt-smi -r 0 raised {type(e).__name__}: {e}", flush=True)
            _t.sleep(6 + 3 * attempt)                         # increasing settle: 9,12,15,18s before re-opening
            try:
                self._ensure(gt)                              # rebuild HetGridEngine (fresh exalens ctx) + set_params
                print(f"[bare-metal auto-recover] back up (attempt {attempt}): N={self.N}, adam.t={self.adam.t}", flush=True)
                return True
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as e:                        # noqa: BLE001  rebuild failed (0xffffffff PCIe-hung) -> reset again
                last_err = e
                print(f"[bare-metal auto-recover] rebuild attempt {attempt} failed: {type(e).__name__}: "
                      f"{str(e)[:90]} — resetting again", flush=True)
        raise RuntimeError(f"[auto-recover] board hard-hung after 4 reset attempts (last {type(last_err).__name__}). "
                           f"Power-cycle the card and re-run with --resume.")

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

    # ---- structural edits (W5 densify-resize: N is runtime on the x280 → in-place resize, no reboot) ------
    def _14_to_P(self, p14):
        import torch
        p = np.asarray(p14, np.float64)
        opq = np.clip(p[:, 10], 1e-4, 1 - 1e-4)                      # [0,1] -> logit (densify works in logit space)
        out = {"mean": p[:, 0:3], "scale": p[:, 3:6], "quat": p[:, 6:10],
               "op": np.log(opq / (1 - opq)), "sh": np.ascontiguousarray(p[:, 11:14])[:, None, :]}
        P = {k: torch.from_numpy(np.ascontiguousarray(v)).double() for k, v in out.items()}
        P["deg"] = self.deg
        return P

    def _resize_keep(self, keep):
        """Momentum-PRESERVING keep-mask resize (prune/cull): slice params + Adam m/v by `keep`, re-lay device."""
        keep = np.asarray(keep, bool)
        if keep.all():
            return self.N
        p14 = self._engine.read_params(); m14, v14 = self._engine.read_moments()
        if int(keep.sum()) < 1:                                     # never nuke the whole model
            keep = np.zeros_like(keep); keep[int(np.argmax(p14[:, 10]))] = True
        self._engine.resize(p14[keep])
        self._engine.set_moments(m14[keep], v14[keep])
        self.N = self._engine.N
        return self.N

    def densify(self, grad_threshold=0.0, n_max=200_000, **k):
        from densify import densify_3d
        import torch
        p14 = self._engine.read_params(); m14, _v = self._engine.read_moments()
        gpos = torch.from_numpy(np.linalg.norm(m14[:, 0:3], axis=1)).double()    # Adam 1st-moment of dL/dmean
        cap = min(int(n_max), self._engine.cap())
        newP, stats = densify_3d(self._14_to_P(p14), gpos, grad_threshold=grad_threshold, n_max=cap,
                                 guard=bool(int(os.environ.get("TT_DENSIFY_GUARD", "1"))))
        stats["n_before"] = self.N
        changed = (stats["clone"] + stats["split"] + stats["prune"]) > 0
        if stats.get("diverged") or not changed:
            stats["n_after"] = self.N
            if stats.get("diverged"):
                stats["reason"] = "non-finite params — densify skipped (model + Adam kept)"
            return stats
        self._engine.resize(self._P_to_14(newP))                    # momentum reset on grow, adam.t kept (ttnn parity)
        self.N = self._engine.N
        stats["n_after"] = self.N
        return stats

    def prune(self, threshold=0.005, **k):
        return self._resize_keep(self._engine.read_params()[:, 10] > float(threshold))   # sigmoid(op) > thr

    def cull(self, keep_mask, **k):
        return self._resize_keep(keep_mask)

    def spawn(self, means, colors, **k):
        means = np.asarray(means, np.float64).reshape(-1, 3)
        colors = np.clip(np.asarray(colors, np.float64).reshape(-1, 3), 0.0, 1.0)
        if means.shape[0] == 0:
            return self.N
        p14 = self._engine.read_params(); m14, v14 = self._engine.read_moments()
        scl = float(np.log(np.exp(p14[:, 3:6]).mean())) - math.log(1.6)   # detail-sized isotropic
        new = np.zeros((means.shape[0], 14)); new[:, 0:3] = means; new[:, 3:6] = scl
        new[:, 6] = 1.0; new[:, 10] = 0.12; new[:, 11:14] = colors        # identity quat, modest opacity, flat RGB
        newP14 = np.concatenate([p14, new], 0)[: self._engine.cap()]
        self._engine.resize(newP14)                                       # existing momentum preserved below, new=0
        z = np.zeros((newP14.shape[0] - p14.shape[0], 14))
        self._engine.set_moments(np.concatenate([m14, z], 0)[: newP14.shape[0]],
                                 np.concatenate([v14, z], 0)[: newP14.shape[0]])
        self.N = self._engine.N
        return self.N

    def reset_opacities(self, prob=0.01, **k):
        p14 = self._engine.read_params(); m14, v14 = self._engine.read_moments()
        p14[:, 10] = np.minimum(p14[:, 10], float(prob))                  # cap opacity low (floater-cull safeguard)
        self._engine.set_params(p14)
        m14[:, 10] = 0.0; v14[:, 10] = 0.0                               # reset only the opacity moment
        self._engine.set_moments(m14, v14)

    def clamp_scale(self, max_log_scale=2.5, **k):
        p14 = self._engine.read_params()
        p14[:, 3:6] = np.minimum(p14[:, 3:6], float(max_log_scale))
        self._engine.set_params(p14)

    def set_lr(self, factor=1.0):
        for k in self.adam.lr:
            self.adam.lr[k] *= float(factor)

    def report(self):
        wh = f"{self._imgw}x{self._imgh}" if self._imgw else "?"
        return (f"bare-metal het GRID (Tensix render + x280 multi-hart Adam, no ttnn), N={self.N}, "
                f"{self.adam.t} steps, {wh}, {self._W} workers, NH={self._NH}")

    def close(self):
        pass
