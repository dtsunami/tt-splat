#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Stand up the ttgs frontend/server on Blackhole, driving the Tenstorrent training backend.

Uses tt-splat's vendored ttgs FastAPI dashboard + controllers (forked from arcgs, lives in
../ttgs) and routes the training stage to our tt-splat pipeline (server/train_tt.py).

  python server/serve_blackhole.py --dataset work/scene --output work/tt_out --port 7860
  # then open http://localhost:7860/training

Env knobs for the host-reference render budget: TT_MAX_POINTS, TT_SIZE.
"""
import argparse, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # vendored ttgs package
sys.path.insert(0, str(Path(__file__).resolve().parent))         # train_tt

# Pre-scan argv so TT_* envs are set BEFORE train_tt imports (it reads TT_DEVICE_RESIDENT at import time).
if "--profile" in sys.argv:
    os.environ["TT_PROFILE"] = "1"
    os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
    os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
    os.environ["TT_DEVICE_RESIDENT"] = "1"

# TT_FAIR=1 — align the ttnn-resident path DOWN to bare-metal's common feature FLOOR for an apples-to-apples
# A/B: DC-only color, every anti-NaN/AA guard OFF, and auto-densify OFF (fixed N). These trainer-level guards
# are read at train_tt import, so set them here first; the cfg-driven knobs (sh_degree/densify/sh_warmup/
# snapshot) are forced after load_config below, since cfg overrides env for those (train_tt.py:365-368).
# The OBJECTIVE is the one knob you get to choose: TT_LOSS picks the SHARED loss both paths run (setdefault,
# so `TT_FAIR=1 TT_LOSS=l1` = the fair floor at L1); it defaults to l2. Everything else is the fixed floor.
if os.environ.get("TT_FAIR") == "1":
    os.environ.setdefault("TT_LOSS", "l2")     # honor an explicit shared objective (l1/l2); else L2
    for _k, _v in {"TT_AA": "0", "TT_SCALE_BAND": "0", "TT_GRAD_CLIP": "0",
                   "TT_PROJ_SANITIZE": "0", "TT_SKIP_STEP": "0", "TT_DSSIM_DEVICE": "0",
                   "TT_DENSIFY": "0", "TT_SH_WARMUP": "0"}.items():
        os.environ[_k] = _v
    print(f"[TT_FAIR] common-feature floor: {os.environ['TT_LOSS'].upper()} loss · DC-only (sh=0) · "
          "no AA/scale-band/grad-clip/proj-floors/skip-nan · densify off (fixed N)")

from ttgs.config import load as load_config
from ttgs.backend.detect import Backend, BackendInfo
from ttgs.viewer.dashboard import DashboardServer
from ttgs.viewer.pipeline_controller import PipelineController
import train_tt


def tt_backend() -> BackendInfo:
    """Probe Tenstorrent Blackhole WITHOUT importing ttnn — importing it initializes the cluster
    and would contend with any other device user (e.g. the comfy SDXL server on board p150).
    The host-reference train loop never opens the device; the device kernels do so explicitly."""
    import importlib.util
    dev = os.path.exists("/dev/tenstorrent/0")
    have_ttnn = importlib.util.find_spec("ttnn") is not None    # installed? — does NOT import/init
    note = ("device present + ttnn installed (host-reference loop; device kernels validated separately)"
            if dev and have_ttnn else "no /dev/tenstorrent or ttnn — host fallback")
    return BackendInfo(Backend.CPU, "Tenstorrent Blackhole", None, True, note)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="COLMAP dataset dir (sparse/0 + images/)")
    ap.add_argument("--output", default="work/tt_out")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="0.0.0.0",
                    help="Interface to bind (default 0.0.0.0 = all IPs; use 127.0.0.1 for local-only)")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--profile", action="store_true",
                    help="live per-step device compute-util (enables tt-metal profiler; implies device-resident)")
    a = ap.parse_args()
    dataset, output = Path(a.dataset), Path(a.output)

    cfg = load_config(None)
    cfg.train.iterations = a.steps
    cfg.train.dashboard_every = 5
    if os.environ.get("TT_FAIR") == "1":
        # cfg overrides env for these, so force the aligned floor here too; also turn snapshots on so
        # /compare + /replay get qualitative frames automatically.
        for _f, _v in (("sh_degree", 0), ("densify", 0), ("sh_warmup", 0)):
            try: setattr(cfg.train, _f, _v)
            except Exception: pass
        if getattr(cfg.train, "snapshot_every", 0) == 0:
            try: cfg.train.snapshot_every = 25   # snapshots default to 25 now; only re-enable if explicitly off
            except Exception: pass
    backend = tt_backend()
    print(f"backend: {backend}")

    frames = dataset / "images" if (dataset / "images").exists() else dataset
    # Route the dashboard's train stage to our TT host-reference loop (train_tt.run is a
    # drop-in for ttgs.stages.train.run) so UI-driven (re)starts use it too — not gsplat.
    pc = PipelineController(output_dir=output, cfg=cfg, backend=backend, frames_dir=frames,
                            train_fn=train_tt.run, train_dataset_dir=dataset)
    pc._set("extract", "done")        # the dataset already has frames + a COLMAP model;
    pc._set("sfm", "done")            # the pipeline starts at the train stage.

    db = DashboardServer(pc, port=a.port, host=a.host)
    print(f"dashboard: {db._banner_url()}/training   (bound {a.host}:{a.port}, Ctrl-C to stop)")

    pc.run_from("train")              # auto-start the first run in the background
    db.run()                          # persistent server — stays up after a run finishes,
                                      # so you can restart / extend iterations from the UI


if __name__ == "__main__":
    main()
