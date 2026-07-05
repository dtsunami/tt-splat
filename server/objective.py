#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
objective.py — the tt-splat MULTI-OBJECTIVE vector + Pareto bookkeeping.

The goal isn't one fast kernel; it's a Pareto frontier across the axes that matter on `star`:
    speed   — total wall-time to a quality target (and step_ms)
    quality — PSNR
    scale   — #gaussians the pipeline sustains
    power   — watts (the low-power / CRT thesis — device FLOP/W)
    util    — matrix-engine occupancy (lighting the engine that idles at 91%)

Every experiment should log an ObjectiveVector so a run becomes a POINT in objective-space, not a
single ms number. Dominant moves (improve >=2 axes, hurt none) get banked; frontier moves get swept
and the non-dominated set is the deliverable. Watts come from `tt-smi -s` (same source as the
render_device power preflight); util from the --profile device profiler when available.
"""
from __future__ import annotations
import os, json, re, subprocess, time
from dataclasses import dataclass, asdict, field


def read_power_w(timeout=25) -> float | None:
    """Board power in watts via `tt-smi -s` (None if unavailable). Cheap enough for per-eval logging."""
    try:
        out = subprocess.run(["tt-smi", "-s"], capture_output=True, text=True, timeout=timeout).stdout
        m = re.search(r'"power":\s*"?\s*([0-9.]+)', out)
        return float(m.group(1)) if m else None
    except Exception:
        return None


@dataclass
class ObjectiveVector:
    # required — every run or kernel probe can fill these
    step: int
    wall_s: float                     # cumulative wall-time (speed: convergence-rate x-axis)
    step_ms: float                    # per-step latency (speed)
    n_gauss: int                      # scale
    # optional axes — None means "not measured here" and is skipped in Pareto comparison
    psnr: float | None = None         # quality (full render vs GT); None for kernel-only probes
    watts: float | None = None        # power
    matrix_util: float | None = None  # utilization (0..100), --profile only
    eval_err: float | None = None     # kernel-level quality: contrib-weighted-L1 / rel-err of an eval probe
    kernel_path: dict = field(default_factory=dict)  # {site: "sfpu"|"intmm"} — engine that ran each eval site
    stage_ms: dict = field(default_factory=dict)     # B/bin/raster/loss/A/D/C breakdown
    tag: str = ""                     # operating-point label (e.g. "sfpu-baseline", "intmm:raster")

    def energy_per_step_j(self):
        return None if self.watts is None else self.watts * self.step_ms / 1e3

    @classmethod
    def from_step(cls, step, wall_s, log, n_gauss, psnr=None, watts=None, kernel_path=None, tag=""):
        """Build a point from the training loop's own per-step dict (device_resident `_log`: keys
        B/bin/raster/loss/A/D/C/step, plus util/dev_us/cores under --profile). util stays in the
        profiler's native 0..100 percentage — no rescaling, so it round-trips to that source."""
        stages = ("B", "bin", "raster", "loss", "A", "D", "C")
        return cls(
            step=int(step), wall_s=round(float(wall_s), 4),
            step_ms=round(float(log.get("step", 0.0)), 3), n_gauss=int(n_gauss),
            psnr=(round(float(psnr), 3) if psnr is not None else None), watts=watts,
            matrix_util=log.get("util"),
            kernel_path=dict(kernel_path or {}), tag=tag,
            stage_ms={k: round(float(log[k]), 3) for k in stages if k in log})


def log_point(path, vec: ObjectiveVector):
    """Append one objective point as JSONL — a Pareto-analyzable run record."""
    with open(path, "a") as f:
        f.write(json.dumps(asdict(vec)) + "\n")


def pareto_front(points, minimize=("wall_s", "step_ms", "watts", "eval_err"),
                 maximize=("psnr", "n_gauss", "matrix_util")):
    """Non-dominated subset of dicts. A point dominates another if it is no worse on every axis and
    strictly better on one. Axes with None are ignored for that comparison (partial dominance)."""
    def better_eq(a, b, k, mini):
        av, bv = a.get(k), b.get(k)
        if av is None or bv is None: return True
        return av <= bv if mini else av >= bv
    def strictly(a, b, k, mini):
        av, bv = a.get(k), b.get(k)
        if av is None or bv is None: return False
        return av < bv if mini else av > bv
    keys = [(k, True) for k in minimize] + [(k, False) for k in maximize]
    front = []
    for p in points:
        dominated = any(
            all(better_eq(q, p, k, mi) for k, mi in keys) and any(strictly(q, p, k, mi) for k, mi in keys)
            for q in points if q is not p)
        if not dominated:
            front.append(p)
    return front


class StarLogger:
    """Live star-vector emitter for the training loop.

    Assembles one ObjectiveVector per step (or every TT_STAR_EVERY steps) from the loop's own
    timing dict and appends it as JSONL, so a run becomes a cloud of points on the frontier rather
    than a single ms number. Construct directly for always-on use, or `from_env()` to stay inert
    (returns None) unless TT_STAR is set.

    Instrument-integrity note: `tt-smi -s` spawns a subprocess (~1s), so sampling power every step
    would inflate the step_ms it is meant to measure. Power is read every `power_every` steps and
    carried forward; every other axis is free (already computed by the step)."""

    def __init__(self, log_path="star_log.jsonl", every=1, power_every=50, kernel_path=None, tag=""):
        self.enabled = os.environ.get("TT_STAR") == "1"
        self.log_path = os.environ.get("TT_STAR_LOG") or log_path
        self.every = int(os.environ.get("TT_STAR_EVERY", every))
        self.power_every = int(os.environ.get("TT_STAR_POWER_EVERY", power_every))
        self.kernel_path = dict(kernel_path or {})
        self.tag = tag
        self._wall = 0.0
        self._watts = None
        self._seen = 0

    @classmethod
    def from_env(cls, kernel_path=None, tag=""):
        """Return a logger iff TT_STAR=1, else None so callers stay zero-cost when off. An explicit
        TT_STAR_TAG env wins over the caller's tag (e.g. a kernel-path label)."""
        if os.environ.get("TT_STAR") != "1":
            return None
        return cls(kernel_path=kernel_path, tag=os.environ.get("TT_STAR_TAG") or tag)

    def log(self, vec: ObjectiveVector):
        """Append a fully-formed vector (back-compat with the simple interface)."""
        if self.enabled:
            log_point(self.log_path, vec)

    def record(self, step, log, n_gauss, psnr=None):
        """Assemble + append one point from a per-step timing dict. Accumulates wall-time from each
        step's own 'step' ms so the speed axis is self-consistent with the instrument itself."""
        if not self.enabled:
            return None
        self._wall += float(log.get("step", 0.0)) / 1e3
        self._seen += 1
        if self.every > 1 and (self._seen % self.every):
            return None
        if self._watts is None or (self._seen % self.power_every == 0):
            self._watts = read_power_w()
        vec = ObjectiveVector.from_step(step, self._wall, log, n_gauss, psnr=psnr,
                                        watts=self._watts, kernel_path=self.kernel_path, tag=self.tag)
        log_point(self.log_path, vec)
        return vec


if __name__ == "__main__":
    # smoke: read the live power axis + emit a sample vector so the harness is end-to-end verifiable
    w = read_power_w()
    v = ObjectiveVector(step=0, wall_s=0.0, step_ms=4954.0, psnr=0.0, n_gauss=32049, watts=w, tag="baseline-probe")
    print("live ObjectiveVector:", json.dumps(asdict(v)))
    print("energy/step (J):", v.energy_per_step_j())
