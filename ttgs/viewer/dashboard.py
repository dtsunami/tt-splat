"""ttgs dashboard — FastAPI server that owns the full pipeline.

Architecture
────────────
  uvicorn (calling thread)      ← always responsive
  PipelineController            ← owns stage threads, exclusions, masks
    └── TrainingController      ← pause/resume/commands for training loop

Routes
──────
  GET  /                         pipeline hub + training monitor
  GET  /images                   image gallery
  GET  /images/list              JSON metadata for all frames
  GET  /images/{name}/thumb      thumbnail JPEG (200 px wide)
  GET  /images/{name}/full       full-resolution image
  GET  /images/{name}/edit       per-image mask editor
  GET  /images/{name}/mask.png   current mask (404 if none)
  POST /images/{name}/mask       save mask  { mask_b64: str }
  DELETE /images/{name}/mask     clear mask
  POST /images/{name}/exclude    mark excluded
  DELETE /images/{name}/exclude  clear exclusion

  GET  /pipeline/status          stage status JSON
  POST /pipeline/run             { from_stage: str }
  POST /pipeline/interrupt

  GET  /state                    latest training snapshot (poll ~500 ms)
  POST /pause                    toggle pause / resume
  POST /command                  training command (see _CommandPayload)
  POST /mcp                      MCP JSON-RPC 2.0 tool interface
"""

from __future__ import annotations

import base64
import io
import json
import queue
import threading
import time as _time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from fastapi import Request as _Request  # Must be at module level — PEP 563 breaks local resolution
from PIL import Image
from pydantic import BaseModel
from rich.console import Console

console = Console()


# ─── TrainingController ───────────────────────────────────────────────────────

class TrainingController:
    """Thread-safe bridge for the training loop.

    FastAPI handlers write from the server thread; training loop reads each step.
    """

    def __init__(self, output_dir: Path | None = None, snapshot_every: int = 0) -> None:
        self._lock        = threading.Lock()
        self._pause_event = threading.Event()
        self._stop_event  = threading.Event()
        self._global_mask: np.ndarray | None = None
        self._commands: queue.Queue[dict[str, Any]] = queue.Queue()
        self._latest: dict[str, Any] | None = None
        self._history: list[dict[str, Any]] = []     # rolling loss history (no images)
        self._output_dir  = output_dir                # for saving latest render to disk
        self._snapshot_every = snapshot_every          # save per-camera snapshots every N steps
        self._live_config: dict[str, Any] = {}        # current training config (set by training loop)
        self._command_log: list[dict[str, Any]] = []  # recent executed commands with stats
        self._densify_log: list[dict[str, Any]] = []  # recent densify events (clone/split/prune per step)
        self._cameras: list[dict[str, Any]] = []      # static per-camera base extrinsics+intrinsics (pose 3D view)
        self._pose: dict[str, Any] = {}               # latest {step, focus, deltas:[[wx,wy,wz,tx,ty,tz]...]}
        self._pose_traj: dict[str, list] = {}         # cam name -> [{step, d:[6]}] history (the flag scrubber)
        self._pointcloud: dict[str, Any] = {}         # {step, means:[[x,y,z]...], colors:[[r,g,b]...]} subsampled
        self._status: dict[str, Any] = {"state": "idle", "message": ""}   # train lifecycle, surfaced in the viewer
        self._events: list[dict[str, Any]] = []        # recent notable events (skip-step / checkpoint / diverged)

    def pause(self) -> None:
        self._pause_event.set()

    def resume(self) -> None:
        self._pause_event.clear()

    # ── train lifecycle status (surfaced to the viewer so a stop/fail isn't a silent freeze) ──
    def set_status(self, state: str, message: str = "") -> None:
        with self._lock:
            self._status = {"state": str(state), "message": str(message)}

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def log_event(self, kind: str, message: str, step: int = 0) -> None:
        with self._lock:
            self._events.append({"kind": str(kind), "message": str(message), "step": int(step)})
            if len(self._events) > 100:
                self._events = self._events[-100:]

    def get_events(self, last_n: int = 12) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events[-last_n:])

    @property
    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def set_global_mask(self, mask: np.ndarray | None) -> None:
        with self._lock:
            self._global_mask = mask

    def queue_command(self, cmd: dict[str, Any]) -> None:
        self._commands.put_nowait(cmd)

    def stop(self) -> None:
        """Signal the training loop to save and exit cleanly."""
        self._stop_event.set()
        # Also un-pause so the loop isn't stuck in wait_if_paused
        self._pause_event.clear()

    @property
    def should_stop(self) -> bool:
        return self._stop_event.is_set()

    def wait_if_paused(self) -> None:
        while self._pause_event.is_set() and not self._stop_event.is_set():
            self._pause_event.wait(0.1)

    def get_mask(self) -> np.ndarray | None:
        with self._lock:
            return self._global_mask

    def drain_commands(self) -> list[dict[str, Any]]:
        cmds: list[dict[str, Any]] = []
        while True:
            try:
                cmds.append(self._commands.get_nowait())
            except queue.Empty:
                break
        return cmds

    def push_update(self, update: dict[str, Any]) -> None:
        with self._lock:
            self._latest = dict(update)  # snapshot — prevents mutation during serialize
            # Append scalar fields to rolling history (no images)
            entry = {k: v for k, v in update.items() if not k.endswith("_b64")}
            self._history.append(entry)
        # Persist per-run telemetry: one scalar JSONL line per push (survives restart, single source
        # for the /compare page curves + replay overlays). Best-effort, non-blocking.
        if self._output_dir is not None:
            try:
                self._output_dir.mkdir(parents=True, exist_ok=True)
                with open(self._output_dir / "telemetry.jsonl", "a") as _tf:
                    _tf.write(json.dumps({**entry, "t": _time.time()}) + "\n")   # t = wall-clock for the ≈wall axis
            except Exception:
                pass
        # Save render/gt/diff per camera to disk (non-blocking, best-effort)
        if self._output_dir is not None:
            try:
                cam = update.get("camera_name", "")
                if cam:
                    stem = Path(cam).stem  # P4120179.JPG → P4120179
                    for key, subdir in (("render_b64", "renders"),
                                        ("gt_b64", "gt"),
                                        ("diff_b64", "diffs")):
                        if key in update:
                            d = self._output_dir / subdir
                            d.mkdir(parents=True, exist_ok=True)
                            (d / f"{stem}.png").write_bytes(
                                base64.b64decode(update[key])
                            )
            except Exception:
                pass
        # Save timestamped snapshots for training-progression videos
        if self._output_dir is not None and self._snapshot_every > 0:
            step = update.get("step", -1)
            if step >= 0 and step % self._snapshot_every == 0:
                try:
                    cam = update.get("camera_name", "")
                    if cam:
                        stem = Path(cam).stem
                        snap_dir = self._output_dir / "snapshots" / stem
                        snap_dir.mkdir(parents=True, exist_ok=True)
                        # Render frame (changes each step)
                        if "render_b64" in update:
                            (snap_dir / f"step_{step:06d}.png").write_bytes(
                                base64.b64decode(update["render_b64"])
                            )
                        # GT frame (constant — save once as reference)
                        gt_path = snap_dir / "gt.png"
                        if "gt_b64" in update and not gt_path.exists():
                            gt_path.write_bytes(
                                base64.b64decode(update["gt_b64"])
                            )
                        # Diff heatmap (changes each step) — qualitative replay + compare
                        if "diff_b64" in update:
                            (snap_dir / f"diff_{step:06d}.png").write_bytes(
                                base64.b64decode(update["diff_b64"])
                            )
                        # Per-snapshot metrics (loss/psnr/l1/n/stage_timings) for the replay overlay
                        (snap_dir / f"step_{step:06d}.json").write_text(json.dumps(entry))
                except Exception:
                    pass

    def get_history(self, last_n: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            if last_n > 0:
                return list(self._history[-last_n:])
            return list(self._history)

    def log_densify(self, stat: dict[str, Any], step: int) -> None:
        """Record one densify event (clone/split/prune + N before/after) for the /densify view feed."""
        with self._lock:
            self._densify_log.append({"step": int(step),
                                      **{k: int(stat.get(k, 0)) for k in
                                         ("clone", "split", "prune", "n_before", "n_after")}})
            self._densify_log = self._densify_log[-200:]

    def get_densify_log(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._densify_log)

    # ---- pose 3D view data (cameras / corrections / flag trajectory) ----
    def set_cameras(self, cams: list[dict[str, Any]]) -> None:
        """Static per-camera base extrinsics+intrinsics (pushed once at train start). Each:
        {name, R:[9] row-major, t:[3], fx, fy, cx, cy}."""
        with self._lock:
            self._cameras = list(cams)

    def push_pose(self, step: int, deltas: list[list[float]], focus: str | None) -> None:
        """Latest per-camera 6-DoF correction δ=(ω,t) + append to each camera's flag trajectory (the
        scroll-wheel history). Called every few steps by the loop; trajectory capped per camera."""
        with self._lock:
            self._pose = {"step": int(step), "focus": focus, "deltas": deltas}
            for cam, d in zip(self._cameras, deltas):
                nm = cam.get("name")
                tr = self._pose_traj.setdefault(nm, [])
                if not tr or tr[-1]["d"] != d:                 # only on change — sparse trajectory
                    tr.append({"step": int(step), "d": list(d)})
                    if len(tr) > 400:
                        del tr[:-400]

    def get_cameras(self) -> dict[str, Any]:
        with self._lock:
            return {"cameras": list(self._cameras), "pose": dict(self._pose)}

    def get_pose_traj(self, camera: str) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._pose_traj.get(camera, []))

    def set_pointcloud(self, step: int, means: list, colors: list) -> None:
        """Subsampled gaussian means+colors for 3D context (pushed periodically)."""
        with self._lock:
            self._pointcloud = {"step": int(step), "means": means, "colors": colors}

    def get_pointcloud(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._pointcloud)

    def get_latest(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._latest) if self._latest is not None else None

    def set_config(self, cfg_dict: dict[str, Any]) -> None:
        with self._lock:
            self._live_config = dict(cfg_dict)

    def get_config(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._live_config)

    def log_command(self, cmd_type: str, step: int,
                    detail: str = "", stats: dict | None = None) -> None:
        with self._lock:
            entry: dict[str, Any] = {
                "type": cmd_type,
                "step": step,
                "time": _time.time(),
                "detail": detail,
            }
            if stats:
                entry["stats"] = stats
            self._command_log.append(entry)
            if len(self._command_log) > 50:
                self._command_log = self._command_log[-50:]

    def get_command_log(self, last_n: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            if last_n > 0:
                return list(self._command_log[-last_n:])
            return list(self._command_log)


# ─── Image helpers ────────────────────────────────────────────────────────────

def _to_b64(arr: np.ndarray) -> str:
    img = Image.fromarray((arr.clip(0, 1) * 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return base64.b64encode(buf.getvalue()).decode()


def _lum_diff_b64(render: np.ndarray, gt: np.ndarray) -> str:
    lum = lambda x: 0.299 * x[:, :, 0] + 0.587 * x[:, :, 1] + 0.114 * x[:, :, 2]
    diff = np.abs(lum(render) - lum(gt))
    r = np.clip(diff * 3, 0, 1)
    g = np.clip(diff * 3 - 1, 0, 1)
    b = np.clip(diff * 3 - 2, 0, 1)
    return _to_b64(np.stack([r, g, b], axis=-1).astype(np.float32))


def build_update(
    step: int,
    total_steps: int,
    loss: float,
    n_gaussians: int,
    camera_name: str,
    render: np.ndarray,
    gt: np.ndarray,
    is_paused: bool = False,
    focus_camera: str | None = None,
    l1: float = 0.0,
    psnr: float = 0.0,
    mse: float = 0.0,
    stage_timings: dict[str, float] | None = None,
    pose_corr: dict[str, float] | None = None,
) -> dict[str, Any]:
    update = {
        "step":         step,
        "total_steps":  total_steps,
        "loss":         round(float(loss), 6),
        "l1":           round(float(l1), 6),
        "psnr":         round(float(psnr), 3),   # dB (was mislabeled "ssim"); higher is better
        "mse":          round(float(mse), 6),    # == loss on the TT path (kept for the stats bar)
        "n_gaussians":  int(n_gaussians),
        "camera_name":  camera_name,
        "is_paused":    is_paused,
        "focus_camera": focus_camera,
        "render_b64":   _to_b64(render),
        "gt_b64":       _to_b64(gt),
        "diff_b64":     _lum_diff_b64(render, gt),
    }
    if stage_timings is not None:    # device-resident per-stage wall (ms): B/bin/raster/loss/A/D/C/step
        update["stage_timings"] = {k: round(float(v), 2) for k, v in stage_timings.items()}
    if pose_corr is not None:        # #1 pose-opt: this camera's current 6-DoF correction magnitude
        update["pose_corr"] = {"dw_deg": round(float(pose_corr.get("dw_deg", 0.0)), 4),
                               "dt": round(float(pose_corr.get("dt", 0.0)), 5)}
    return update


# ─── Pydantic models ──────────────────────────────────────────────────────────

class _MaskPayload(BaseModel):
    mask_b64: str

class _CommandPayload(BaseModel):
    type: str
    threshold:     float        = 0.005
    max_log_scale: float        = 2.5
    lr_factor:     float        = 1.0
    camera_name:   str | None   = None
    points:        Any          = None     # bubble-gun screen points [[x,y], ...]
    n_per:         int          = 3        # splats spawned per click point
    brush:         float        = 4.0      # spawn jitter / depth-search radius (px)
    omega:         Any          = None     # pose_nudge: so(3) rotation correction [rx,ry,rz] (rad)
    trans:         Any          = None     # pose_nudge: translation correction [tx,ty,tz] (world units)

class _PipelineRunPayload(BaseModel):
    from_stage: str


# ─── MCP tool list ────────────────────────────────────────────────────────────

_MCP_TOOLS = [
    {"name": "get_state",
     "description": "Current training state + render/diff images. Call first to assess quality.",
     "inputSchema": {"type": "object", "properties": {
         "include_images": {"type": "boolean"}}}},
    {"name": "set_pause",
     "description": "Pause or resume training.",
     "inputSchema": {"type": "object", "properties": {
         "paused": {"type": "boolean"}}, "required": ["paused"]}},
    {"name": "prune_gaussians",
     "description": "Remove low-opacity Gaussians (floaters). threshold: 0–1, default 0.005.",
     "inputSchema": {"type": "object", "properties": {
         "threshold": {"type": "number"}}}},
    {"name": "clamp_scale",
     "description": "Kill elongated needle Gaussians by clamping log-scale. Typical: 1.5–3.0.",
     "inputSchema": {"type": "object", "properties": {
         "max_log_scale": {"type": "number"}}}},
    {"name": "set_lr_scale",
     "description": "Multiply all LRs by factor. >1 speeds up, <1 stabilises.",
     "inputSchema": {"type": "object", "properties": {
         "factor": {"type": "number"}}, "required": ["factor"]}},
    {"name": "set_loss",
     "description": "Hot-swap the training objective live (no restart). loss_type: 'l1' | 'l2' (aka 'mse', "
                    "matches the bare-metal x280 SSE objective — use for a fair path A/B) | 'l1_dssim' "
                    "(3DGS default). lambda_dssim (0-1) weights D-SSIM, l1_dssim only.",
     "inputSchema": {"type": "object", "properties": {
         "loss_type": {"type": "string", "enum": ["l1", "l2", "mse", "l1_dssim"]},
         "lambda_dssim": {"type": "number"}}}},
    {"name": "focus_camera",
     "description": "Lock training to one camera (null to clear).",
     "inputSchema": {"type": "object", "properties": {
         "name": {"type": ["string", "null"]}}, "required": ["name"]}},
    {"name": "densify_now",
     "description": "Clone/split high-gradient Gaussians + prune floaters now — grows the model toward detail.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "reset_opacities",
     "description": "Reset all opacities to near-zero.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "pose_nudge",
     "description": "Nudge one camera's pose (requires pose_opt on — set via update_config{pose_opt:1}). "
                    "'grab the ghosting camera and nudge' — omega=so(3) rotation [rx,ry,rz] rad, "
                    "trans=[tx,ty,tz] world units.",
     "inputSchema": {"type": "object", "properties": {
         "name":  {"type": "string"},
         "omega": {"type": "array", "items": {"type": "number"}},
         "trans": {"type": "array", "items": {"type": "number"}}}, "required": ["name"]}},
    {"name": "save_checkpoint",
     "description": "Save checkpoint immediately.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "get_pipeline_status",
     "description": "Get current pipeline stage statuses (extract/sfm/train/export).",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "run_pipeline",
     "description": "Start or restart pipeline from a stage: extract | sfm | train | export.",
     "inputSchema": {"type": "object", "properties": {
         "from_stage": {"type": "string"}}, "required": ["from_stage"]}},
    {"name": "interrupt_pipeline",
     "description": "Interrupt the currently running pipeline stage.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "list_frames",
     "description": "List all frames with excluded/masked status.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "exclude_image",
     "description": "Exclude or include an image from SfM and training.",
     "inputSchema": {"type": "object", "properties": {
         "name": {"type": "string"},
         "excluded": {"type": "boolean"}}, "required": ["name", "excluded"]}},
    {"name": "get_config",
     "description": "Get current live training config (iterations, save_every, snapshot_every, etc.).",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "update_config",
     "description": "Update training config on-the-fly. All fields below are honored live by the TT backend.",
     "inputSchema": {"type": "object", "properties": {
         "iterations":        {"type": "integer", "description": "Max training steps (live)"},
         "save_every":        {"type": "integer", "description": "Periodic splat.ply checkpoint every N steps (0=end only)"},
         "snapshot_every":    {"type": "integer", "description": "Per-camera snapshot interval (0=off)"},
         "dashboard_every":   {"type": "integer", "description": "Dashboard push interval (live)"},
         "lambda_dssim":      {"type": "number",  "description": "D-SSIM loss weight: (1-λ)·L1 + λ·(1-SSIM)"},
         "densify_from":      {"type": "integer", "description": "Step to start adaptive densification"},
         "densify_until":     {"type": "integer", "description": "Step to stop densification"},
         "densify_every":     {"type": "integer", "description": "Densify interval in steps"},
         "densify_grad_threshold": {"type": "number", "description": "Positional-grad cutoff to clone/split (0 = adaptive mean+std)"},
         "opacity_reset_every": {"type": "integer", "description": "Periodic opacity-reset cadence (densify floater safeguard; 0=off)"},
         "densify":           {"type": "integer", "description": "#5 auto adaptive densification (clone/split/prune) on the from/until/every schedule: 1=on, 0=off (live). Default on."},
         "pose_opt":      {"type": "integer", "description": "#1 trainable camera extrinsics (gsplat pose_opt): 1=on, 0=off"},
         "pose_opt_lr":   {"type": "number",  "description": "Adam lr on the per-camera 6-DoF correction δ=(ω,t)"},
         "pose_opt_reg":  {"type": "number",  "description": "L2 prior pulling the pose correction δ toward 0"},
         "pose_opt_from": {"type": "integer", "description": "Warm-up: optimize poses only after this step"},
         "sh_warmup":     {"type": "integer", "description": "#2 progressive-SH: steps per SH band (0=full degree from step 1). Default 1000; applied at run start."},
         "aa":            {"type": "integer", "description": "#3 Mip-Splatting anti-alias opacity compensation: 1=on, 0=off. Default on; applied at run start."},
         "scene_scale_lr":{"type": "integer", "description": "#4 scale mean LR by scene extent for cross-capture transfer: 1=on, 0=off. Default on; applied at run start."},
     }}},
]


# ─── FastAPI app ──────────────────────────────────────────────────────────────

def mount_run_comparison_routes(app, runs_root_fn, current_name_fn=None, tpl=None):
    """Mount the run-comparison + replay routes on *app*.

    A "run" is a child dir of the runs root holding recorded telemetry.jsonl and/or
    snapshots/<cam>/{step_*.png,diff_*.png,gt.png,step_*.json}. These routes read
    ONLY from disk — never from a live trainer — so they are shared verbatim by the
    live dashboard (build_app) and the standalone compare-only viewer (build_compare_app).

      runs_root_fn()    -> Path whose immediate children are runs (--output dirs)
      current_name_fn() -> name of the in-progress run, or None (viewer passes None)
      tpl               -> templates dir (defaults to ./templates next to this file)
    """
    from fastapi.responses import HTMLResponse, Response
    _tpl = tpl or (Path(__file__).parent / "templates")
    _current = current_name_fn or (lambda: None)

    def _run_dir(name: str):
        if not name or "/" in name or ".." in name:
            return None
        root = runs_root_fn()
        p = (root / name).resolve()
        return p if (root in p.parents and p.is_dir()) else None

    def _run_meta(d: Path) -> dict:
        tl, snaps = d / "telemetry.jsonl", d / "snapshots"
        cams = sorted(p.name for p in snaps.iterdir() if p.is_dir()) if snaps.is_dir() else []
        return {"name": d.name, "has_telemetry": tl.is_file(),
                "telemetry_lines": (sum(1 for _ in open(tl)) if tl.is_file() else 0),
                "snapshot_cams": cams, "has_ply": (d / "splat.ply").is_file()}

    @app.get("/compare", response_class=HTMLResponse)
    async def compare_page():
        return HTMLResponse(_tpl.joinpath("compare.html").read_text(encoding="utf-8"))

    @app.get("/replay", response_class=HTMLResponse)
    async def replay_page():
        return HTMLResponse(_tpl.joinpath("replay.html").read_text(encoding="utf-8"))

    @app.get("/doe", response_class=HTMLResponse)
    async def doe_page():
        return HTMLResponse(_tpl.joinpath("doe.html").read_text(encoding="utf-8"))

    @app.get("/runs")
    async def list_runs():
        root = runs_root_fn()
        runs = [_run_meta(d) for d in sorted(root.iterdir())
                if d.is_dir() and ((d / "telemetry.jsonl").is_file() or (d / "snapshots").is_dir())] \
               if root.is_dir() else []
        return {"runs": runs, "current": _current()}

    @app.get("/run/{name}/telemetry")
    async def run_telemetry(name: str):
        d = _run_dir(name)
        if d is None:
            return Response(status_code=404)
        tl = d / "telemetry.jsonl"
        pts = []
        if tl.is_file():
            for line in open(tl):
                line = line.strip()
                if line:
                    try: pts.append(json.loads(line))
                    except Exception: pass
        return {"points": pts}

    @app.get("/run/{name}/meta")
    async def run_meta(name: str):
        d = _run_dir(name)
        if d is None:
            return Response(status_code=404)
        p = d / "meta.json"
        if p.is_file():
            try: return json.loads(p.read_text())
            except Exception: pass
        return {}

    @app.get("/run/{name}/snapshots")
    async def run_snapshots(name: str):
        d = _run_dir(name)
        if d is None:
            return Response(status_code=404)
        snaps, out = d / "snapshots", {}
        if snaps.is_dir():
            for camd in sorted(snaps.iterdir()):
                if camd.is_dir():
                    out[camd.name] = sorted(int(p.stem.split("_")[1]) for p in camd.glob("step_*.png"))
        return {"cams": out}

    @app.get("/run/{name}/frame")
    async def run_frame(name: str, cam: str, step: int = 0, kind: str = "render"):
        d = _run_dir(name)
        if d is None or "/" in cam or ".." in cam:
            return Response(status_code=404)
        sd = d / "snapshots" / cam
        path = (sd / "gt.png" if kind == "gt"
                else sd / f"diff_{step:06d}.png" if kind == "diff"
                else sd / f"step_{step:06d}.png")
        if not path.is_file():
            return Response(status_code=404)
        return Response(path.read_bytes(), media_type="image/png")


def _mount_static_and_favicon(app, static: Path):
    """The /static/{file} + /favicon.ico routes, shared by the full dashboard and
    the standalone compare viewer."""
    from fastapi.responses import Response
    _static = Path(static)

    @app.get("/static/{filename:path}")
    async def static_file(filename: str):
        path = (_static / filename).resolve()
        if _static.resolve() not in path.parents or not path.is_file():   # serve subdirs (vendor/) safely, no ../ escape
            return Response(status_code=404)
        ct = "text/css" if filename.endswith(".css") else \
             "application/javascript" if filename.endswith(".js") else \
             "application/octet-stream"
        return Response(content=path.read_bytes(), media_type=ct)

    @app.get("/favicon.ico")
    async def favicon():
        svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'>"
               "<text y='1.05em' font-size='28'>🫧</text></svg>")
        return Response(content=svg, media_type="image/svg+xml")


def build_compare_app(runs_root):
    """Standalone, training-free FastAPI app: the /compare + /replay viewer served
    against runs already recorded under *runs_root* (each child dir = one --output).

    No device, no ttnn, no dataset, no PipelineController — it only reads telemetry.jsonl
    + snapshots/ off disk, so it boots instantly and can run alongside a live training
    dashboard on another port. The compare/replay templates carry the full nav bar, so
    the live-only links (/training, /pose, …) are bounced back to /compare instead of 404."""
    from fastapi import FastAPI
    from fastapi.responses import RedirectResponse

    runs_root = Path(runs_root).resolve()
    app = FastAPI(title="ttgs compare")
    here = Path(__file__).parent

    mount_run_comparison_routes(app, lambda: runs_root, lambda: None, here / "templates")
    _mount_static_and_favicon(app, here / "static")

    async def _to_compare():
        return RedirectResponse("/compare")
    app.add_api_route("/", _to_compare, include_in_schema=False)
    for _live in ("/training", "/pose", "/densify", "/images"):
        app.add_api_route(_live, _to_compare, include_in_schema=False)
    return app


def run_compare_server(runs_root, port: int = 7862, host: str = "0.0.0.0") -> None:
    """Launch the standalone compare/replay viewer (blocks; Ctrl-C to stop).

    No device / ttnn / dataset — just serves already-recorded runs under *runs_root*.
    Defaults to port 7862 so it coexists with a live training dashboard on 7860."""
    import socket
    import uvicorn

    runs_root = Path(runs_root).resolve()
    app = build_compare_app(runs_root)
    n = sum(1 for d in runs_root.iterdir()
            if d.is_dir() and ((d / "telemetry.jsonl").is_file() or (d / "snapshots").is_dir())) \
        if runs_root.is_dir() else 0

    shown = host                                            # banner: show a reachable URL
    if host in ("0.0.0.0", "::", ""):
        shown = "localhost"
        try:                                                # best-effort primary LAN IP (no traffic sent)
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80)); shown = s.getsockname()[0]; s.close()
        except Exception:
            pass
    url = f"http://{shown}:{port}"
    console.print(f"[bold cyan]compare viewer[/] [link={url}/compare]{url}/compare[/link]  "
                  f"[dim]{n} run(s) under {runs_root}  ·  bound {host}:{port}  ·  Ctrl-C to stop[/]")
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="error"))
    try:
        server.run()
    except KeyboardInterrupt:
        console.print("\n[yellow]compare viewer[/] stopped.")
        server.should_exit = True


def build_app(pipeline):
    """Build the FastAPI app.

    *pipeline* is a PipelineController (or any object with a .training attribute
    that is a TrainingController).  For training-only use pass an object with
    training=<TrainingController>.
    """
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse, Response

    app = FastAPI(title="ttgs dashboard")
    # NOTE: always use pipeline.training (not a cached reference) — the
    # PipelineController creates a fresh TrainingController for each run,
    # so a snapshot taken here would go stale.

    # Blackhole hardware monitor via tt-smi (optional — degrades gracefully)
    _gpu_mon = None
    try:
        from ttgs.backend.tt_monitor import TtSmiMonitor as GpuMonitor
        _gpu_mon = GpuMonitor()
        if _gpu_mon.available:
            _gpu_mon.start()
        else:
            _gpu_mon = None
    except Exception:
        pass

    _tpl    = Path(__file__).parent / "templates"
    _static = Path(__file__).parent / "static"

    # ── HTML pages ─────────────────────────────────────────────────────────

    @app.get("/", response_class=HTMLResponse)
    async def root():
        return HTMLResponse(_tpl.joinpath("dashboard.html").read_text(encoding="utf-8"))

    @app.get("/training", response_class=HTMLResponse)
    async def training_page():
        return HTMLResponse(_tpl.joinpath("training.html").read_text(encoding="utf-8"))

    @app.get("/pose", response_class=HTMLResponse)
    async def pose_page():
        return HTMLResponse(_tpl.joinpath("pose.html").read_text(encoding="utf-8"))

    @app.get("/densify", response_class=HTMLResponse)
    async def densify_page():
        return HTMLResponse(_tpl.joinpath("densify.html").read_text(encoding="utf-8"))

    @app.get("/images", response_class=HTMLResponse)
    async def gallery_page():
        return HTMLResponse(_tpl.joinpath("gallery.html").read_text(encoding="utf-8"))

    @app.get("/images/{name}/edit", response_class=HTMLResponse)
    async def image_edit_page(name: str):
        html = _tpl.joinpath("image_edit.html").read_text(encoding="utf-8")
        return HTMLResponse(html.replace("__IMAGE_NAME__", name))

    @app.get("/docs/{name}", response_class=HTMLResponse)
    async def docs_cartoon(name: str):
        """Serve the human-friendly HTML 'cartoon' explainers from the repo docs/ dir
        (adam_cartoon.html, pipeline_cartoon.html). Restricted to .html basenames in docs/."""
        if not name.endswith(".html") or "/" in name or ".." in name:
            return Response(status_code=404)
        path = Path(__file__).resolve().parents[2] / "docs" / name
        if not path.is_file():
            return Response(status_code=404)
        return HTMLResponse(path.read_text(encoding="utf-8"))

    # ── Run comparison + replay (shared with the standalone `ttgs compare` viewer) ──
    # A "run" is an --output dir sibling under the runs root (the current run's parent dir).
    # Recording (push_update) persists telemetry.jsonl + snapshots/<cam>/{step_*.png,diff_*.png,step_*.json}.
    def _runs_root() -> Path:
        od = getattr(pipeline.training, "_output_dir", None)
        return Path(od).resolve().parent if od else Path("work").resolve()

    def _cur_run_name():
        cur = getattr(pipeline.training, "_output_dir", None)
        return Path(cur).name if cur else None

    mount_run_comparison_routes(app, _runs_root, _cur_run_name, _tpl)
    _mount_static_and_favicon(app, _static)

    # ── Image data routes ───────────────────────────────────────────────────

    @app.get("/images/list")
    async def images_list():
        return pipeline.list_frames()

    @app.get("/frames.json")
    async def frames_json():
        """Unified per-frame edit state (exclusions + masks + filters).

        Polled by the editor for real-time updates.  Written automatically
        whenever any edit changes.
        """
        return pipeline.read_frames_json()

    @app.get("/images/{name}/thumb")
    async def image_thumb(name: str):
        path = pipeline.frames_dir / name
        if not path.exists():
            return JSONResponse(status_code=404, content={"error": "not found"})
        img = Image.open(path).convert("RGB")
        img.thumbnail((240, 180), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=72)
        return Response(buf.getvalue(), media_type="image/jpeg")

    @app.get("/images/{name}/full")
    async def image_full(name: str):
        from fastapi.responses import FileResponse
        path = pipeline.frames_dir / name
        if not path.exists():
            return JSONResponse(status_code=404, content={"error": "not found"})
        return FileResponse(str(path))

    @app.get("/images/{name}/processed")
    async def image_processed(name: str):
        """Serve the filter-processed frame, or fall back to the raw frame."""
        from fastapi.responses import FileResponse
        processed = pipeline.output_dir / "processed_frames" / name
        if processed.exists():
            return FileResponse(str(processed))
        raw = pipeline.frames_dir / name
        if raw.exists():
            return FileResponse(str(raw))
        return JSONResponse(status_code=404, content={"error": "not found"})

    @app.get("/images/{name}/mask.png")
    async def get_image_mask(name: str):
        p = pipeline.mask_path(name)
        if not p.exists():
            return JSONResponse(status_code=404, content={"error": "no mask"})
        return Response(p.read_bytes(), media_type="image/png")

    @app.post("/images/{name}/mask")
    async def save_image_mask(name: str, payload: _MaskPayload):
        data = base64.b64decode(payload.mask_b64)
        img  = Image.open(io.BytesIO(data)).convert("L")
        mask = np.array(img, dtype=np.float32) / 255.0
        pipeline.save_mask(name, mask)
        return {"ok": True}

    @app.delete("/images/{name}/mask")
    async def delete_image_mask(name: str):
        pipeline.delete_mask(name)
        return {"ok": True}

    @app.get("/images/{name}/colmap")
    async def colmap_features(name: str):
        data = pipeline.get_colmap_features(name)
        if data is None:
            return JSONResponse(status_code=404, content={"error": "no SfM data"})
        return data

    @app.get("/images/{name}/mask-data")
    async def get_mask_data(name: str):
        return pipeline.get_mask_data(name)

    @app.post("/images/{name}/mask-data")
    async def save_mask_data(name: str, request: _Request):
        data = await request.json()
        pipeline.save_mask_data(name, data)
        # Tell the training loop to reload this mask from disk
        pipeline.training.queue_command({
            "type": "reload_masks", "image_name": name,
        })
        return {"ok": True}

    @app.post("/images/{name}/exclude")
    async def exclude_image(name: str):
        pipeline.set_exclusion(name, True)
        return {"ok": True, "excluded": True}

    @app.delete("/images/{name}/exclude")
    async def include_image(name: str):
        pipeline.set_exclusion(name, False)
        return {"ok": True, "excluded": False}

    # ── Pipeline control ────────────────────────────────────────────────────

    @app.get("/pipeline/status")
    async def pipeline_status():
        return pipeline.get_status()

    @app.post("/pipeline/run")
    async def pipeline_run(payload: _PipelineRunPayload):
        err = pipeline.run_from(payload.from_stage)
        if err:
            return JSONResponse(status_code=400, content={"error": err})
        return {"ok": True, "from_stage": payload.from_stage}

    @app.post("/pipeline/interrupt")
    async def pipeline_interrupt():
        pipeline.interrupt()
        return {"ok": True}

    # ── GPU hardware metrics ──────────────────────────────────────────────

    @app.get("/gpu")
    async def gpu_metrics():
        if _gpu_mon is None:
            return JSONResponse({"available": False})
        data = _gpu_mon.snapshot()
        data["available"] = bool(data)
        return data

    # ── Command log ──────────────────────────────────────────────────────

    @app.get("/state/commands")
    async def state_commands(last: int = 20):
        return pipeline.training.get_command_log(last_n=last)

    # ── Live training config ──────────────────────────────────────────────

    @app.get("/config")
    async def get_config():
        return pipeline.training.get_config()

    @app.post("/config")
    async def update_config(request: _Request):
        data = await request.json()
        pipeline.training.queue_command({"type": "update_config", **data})
        return {"ok": True, "queued": data}

    # ── Training state (polled by dashboard) ────────────────────────────────

    @app.get("/densify/log")
    async def densify_log():
        """Recent densify events (clone/split/prune + N before/after per step) — for the /densify view feed."""
        return pipeline.training.get_densify_log()

    @app.get("/cameras")
    async def cameras():
        """Static per-camera base extrinsics+intrinsics + the latest 6-DoF corrections — pose 3D view."""
        return pipeline.training.get_cameras()

    @app.get("/pose/history")
    async def pose_history(camera: str):
        """One camera's correction trajectory [{step, d:[ωx,ωy,ωz,tx,ty,tz]}] — the flag scrubber."""
        return pipeline.training.get_pose_traj(camera)

    @app.get("/pointcloud")
    async def pointcloud():
        """Subsampled gaussian means+colors for 3D context in the pose view."""
        return pipeline.training.get_pointcloud()

    @app.get("/state/history")
    async def state_history(last: int = 0, camera: str = ""):
        """Return loss history. Optional ?last=N or ?camera=name filters."""
        history = pipeline.training.get_history(last_n=last)
        if camera:
            history = [h for h in history if h.get("camera_name") == camera]
        return history

    @app.get("/state")
    async def state():
        latest = pipeline.training.get_latest()
        st = pipeline.training.get_status()
        if latest is None:
            if st.get("state", "idle") == "idle":
                return Response(status_code=204)
            # no render yet but training has a status to report (e.g. failed at startup)
            latest = {"step": 0, "total_steps": 0, "loss": 0.0, "l1": 0.0, "mse": 0.0,
                      "psnr": 0.0, "n_gaussians": 0, "camera_name": "", "is_paused": False}
        latest = {**latest, "train_status": st, "train_events": pipeline.training.get_events(8)}
        # Serialize once to avoid Content-Length mismatch when the dict
        # is mutated between Starlette's two serialization passes.
        body = json.dumps(latest).encode()
        return Response(content=body, media_type="application/json")

    @app.post("/pause")
    async def toggle_pause():
        if pipeline.training.is_paused:
            pipeline.training.resume()
            return {"paused": False}
        else:
            pipeline.training.pause()
            return {"paused": True}

    @app.post("/mask")
    async def set_global_mask(payload: _MaskPayload):
        data = base64.b64decode(payload.mask_b64)
        img  = Image.open(io.BytesIO(data)).convert("L")
        mask = np.array(img, dtype=np.float32) / 255.0
        pipeline.training.set_global_mask(mask)
        return {"ok": True, "shape": list(mask.shape)}

    @app.delete("/mask")
    async def clear_global_mask():
        pipeline.training.set_global_mask(None)
        return {"ok": True}

    @app.post("/command")
    async def command(payload: _CommandPayload):
        pipeline.training.queue_command(payload.model_dump())
        return {"ok": True}

    # ── MCP JSON-RPC 2.0 ───────────────────────────────────────────────────

    @app.post("/mcp")
    async def mcp(request: _Request):
        body   = await request.json()
        rpc_id = body.get("id")
        method = body.get("method", "")
        params = body.get("params", {})

        def ok(result):
            return {"jsonrpc": "2.0", "id": rpc_id, "result": result}
        def err(code, msg):
            return {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": code, "message": msg}}
        def tok(*blocks):
            return ok({"content": list(blocks)})
        def terr(msg):
            return ok({"content": [{"type": "text", "text": f"Error: {msg}"}], "isError": True})
        def txt(s):
            return {"type": "text", "text": str(s)}
        def img_block(b64):
            return {"type": "image", "data": b64, "mimeType": "image/png"}

        if method == "initialize":
            return ok({"protocolVersion": "2024-11-05",
                       "capabilities": {"tools": {}},
                       "serverInfo": {"name": "ttgs", "version": "1.0"}})
        if method == "notifications/initialized":
            return ok({})
        if method == "tools/list":
            return ok({"tools": _MCP_TOOLS})
        if method != "tools/call":
            return err(-32601, f"Method not found: {method!r}")

        tool = params.get("name", "")
        args = params.get("arguments", {})

        # ── training tools ─────────────────────────────────────────────
        if tool == "get_state":
            latest = pipeline.training.get_latest()
            if latest is None:
                return tok(txt("Training has not started yet."))
            scalar = {k: v for k, v in latest.items() if not k.endswith("_b64")}
            blocks = [txt(json.dumps(scalar, indent=2))]
            if args.get("include_images", True):
                blocks += [img_block(latest["render_b64"]),
                           img_block(latest["diff_b64"])]
            return tok(*blocks)

        if tool == "set_pause":
            if args.get("paused"):
                pipeline.training.pause();  return tok(txt("Paused."))
            else:
                pipeline.training.resume(); return tok(txt("Resumed."))

        if tool == "prune_gaussians":
            t = float(args.get("threshold", 0.005))
            pipeline.training.queue_command({"type": "prune", "threshold": t})
            return tok(txt(f"prune queued (threshold={t:.3f})"))

        if tool == "clamp_scale":
            v = float(args.get("max_log_scale", 2.5))
            pipeline.training.queue_command({"type": "clamp_scale", "max_log_scale": v})
            return tok(txt(f"clamp_scale queued (max={v})"))

        if tool == "set_lr_scale":
            f = args.get("factor")
            if f is None: return terr("'factor' required")
            pipeline.training.queue_command({"type": "set_lr", "lr_factor": float(f)})
            return tok(txt(f"set_lr queued (×{f})"))

        if tool == "set_loss":
            cmd = {"type": "set_loss"}
            if args.get("loss_type") is not None: cmd["loss_type"] = str(args["loss_type"])
            if args.get("lambda_dssim") is not None: cmd["lambda_dssim"] = float(args["lambda_dssim"])
            if "loss_type" not in cmd and "lambda_dssim" not in cmd:
                return terr("set_loss needs 'loss_type' and/or 'lambda_dssim'")
            pipeline.training.queue_command(cmd)
            return tok(txt(f"set_loss queued ({cmd.get('loss_type', 'unchanged')}"
                           + (f", λ={cmd['lambda_dssim']}" if 'lambda_dssim' in cmd else "") + ")"))

        if tool == "focus_camera":
            n = args.get("name")
            pipeline.training.queue_command({"type": "focus_camera", "camera_name": n})
            return tok(txt(f"focus_camera → {n!r}"))

        if tool == "densify_now":
            pipeline.training.queue_command({"type": "densify_now"})
            return tok(txt("densify_now queued — clone/split high-grad Gaussians + prune floaters next step."))

        if tool == "reset_opacities":
            pipeline.training.queue_command({"type": "reset_opacities"})
            return tok(txt("reset_opacities queued"))

        if tool == "pose_nudge":
            n = args.get("name")
            if not n: return terr("'name' required")
            pipeline.training.queue_command({"type": "pose_nudge", "camera_name": n,
                                             "omega": args.get("omega", [0, 0, 0]),
                                             "trans": args.get("trans", [0, 0, 0])})
            return tok(txt(f"pose_nudge queued for {n!r} (ω={args.get('omega')}, t={args.get('trans')})"))

        if tool == "save_checkpoint":
            pipeline.training.queue_command({"type": "save"})
            return tok(txt("save queued"))

        # ── pipeline tools ─────────────────────────────────────────────
        if tool == "get_pipeline_status":
            return tok(txt(json.dumps(pipeline.get_status(), indent=2)))

        if tool == "run_pipeline":
            s = args.get("from_stage")
            if not s: return terr("'from_stage' required")
            e = pipeline.run_from(s)
            return tok(txt(f"Error: {e}" if e else f"Pipeline running from '{s}'"))

        if tool == "interrupt_pipeline":
            pipeline.interrupt()
            return tok(txt("Interrupted."))

        if tool == "list_frames":
            frames = pipeline.list_frames()
            summary = f"{len(frames)} frames, " \
                      f"{sum(1 for f in frames if f['excluded'])} excluded, " \
                      f"{sum(1 for f in frames if f['masked'])} masked"
            return tok(txt(summary), txt(json.dumps(frames[:50], indent=2)))

        if tool == "exclude_image":
            n = args.get("name"); ex = args.get("excluded")
            if n is None or ex is None: return terr("'name' and 'excluded' required")
            pipeline.set_exclusion(n, ex)
            return tok(txt(f"{'Excluded' if ex else 'Included'}: {n}"))

        if tool == "get_config":
            cfg = pipeline.training.get_config()
            return tok(txt(json.dumps(cfg, indent=2) if cfg else "No config — training not started."))

        if tool == "update_config":
            pipeline.training.queue_command({"type": "update_config", **args})
            return tok(txt(f"Config update queued: {json.dumps(args)}"))

        return terr(f"Unknown tool: {tool!r}")

    return app


# ─── Server lifecycle ─────────────────────────────────────────────────────────

class DashboardServer:
    """Owns the uvicorn server; pipeline runs in a background thread.

    Usage:
        server = DashboardServer(pipeline_controller, port=7860)
        server.run()           # blocks — uvicorn in calling thread
        server.stop()          # signal shutdown from another thread
    """

    def __init__(self, pipeline, port: int = 7860, host: str = "0.0.0.0") -> None:
        self._pipeline = pipeline
        self._port     = port
        self._host     = host          # "0.0.0.0" = all interfaces; "127.0.0.1" = local-only
        self._server   = None

    def _banner_url(self) -> str:
        """URL to print. When bound to all interfaces, show the LAN IP so remote
        clients know where to point; otherwise show the bound host."""
        if self._host not in ("0.0.0.0", "::", ""):
            return f"http://{self._host}:{self._port}"
        import socket
        ip = "localhost"
        try:                                  # best-effort primary LAN IP (no traffic sent)
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80)); ip = s.getsockname()[0]; s.close()
        except Exception:
            pass
        return f"http://{ip}:{self._port}"

    @property
    def controller(self):
        """Back-compat: expose the training controller."""
        return self._pipeline.training

    def run(self) -> None:
        import uvicorn
        app    = build_app(self._pipeline)
        config = uvicorn.Config(app, host=self._host, port=self._port, log_level="error")
        self._server = uvicorn.Server(config)
        url = self._banner_url()
        console.print(f"[bold cyan]dashboard[/] [link={url}]{url}[/link]  "
                      f"[dim](bound {self._host}:{self._port})  MCP → {url}/mcp[/dim]  Ctrl-C to stop")
        try:
            self._server.run()
        except KeyboardInterrupt:
            console.print("\n[yellow]dashboard[/] stopped.")
            self._pipeline.training.stop()
            self._server.should_exit = True

    def run_training(self, fn: Callable, *args: Any, **kwargs: Any) -> Any:
        """Run *fn* in a background thread; uvicorn in calling thread.

        Ctrl-C triggers a graceful shutdown: training is interrupted via
        a 'save' command so it can write a checkpoint before exiting.
        """
        import uvicorn

        result_box: list = []
        exc_box:    list = []

        app    = build_app(self._pipeline)
        config = uvicorn.Config(app, host=self._host, port=self._port,
                                log_level="error")
        server = uvicorn.Server(config)
        self._server = server

        def _train():
            try:
                self._pipeline.training.set_status("running", "training")
                result_box.append(fn(*args, **kwargs))
                self._pipeline.training.set_status("done", "training complete")
                server.should_exit = True                 # clean finish → shut the server down
            except Exception as exc:
                import traceback
                exc_box.append(exc)
                tb = traceback.format_exc().strip().splitlines()
                self._pipeline.training.set_status("failed", str(exc))
                self._pipeline.training.log_event("error", tb[-1] if tb else str(exc))
                console.print(f"[bold red]training thread crashed:[/] {exc}")
                console.print(f"[dim]{traceback.format_exc()}[/]")
                # keep the dashboard ALIVE so the failure is visible in the viewer (Ctrl-C to exit)

        t = threading.Thread(target=_train, daemon=False, name="ttgs-training")
        t.start()

        url = self._banner_url()
        console.print(f"[bold cyan]dashboard[/] [link={url}]{url}[/link]  "
                      f"[dim](bound {self._host}:{self._port})  MCP → {url}/mcp[/dim]")
        try:
            server.run()
        except KeyboardInterrupt:
            console.print("\n[yellow]dashboard[/] shutting down…")
            # Signal the training loop to save + exit cleanly
            self._pipeline.training.stop()
            server.should_exit = True

        t.join(timeout=60)

        if exc_box:
            raise exc_box[0]
        return result_box[0] if result_box else None

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
