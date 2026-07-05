#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
star_compare.py — read a star_log.jsonl and SHOW the multi-objective frontier.

The star instrument (objective.StarLogger + the int-matmul probes) scatters points into JSONL; this
turns that cloud into something you can read: every point, the Pareto-non-dominated set, and a
per-kernel-path summary so an `intmm:*` run sits next to its `sfpu-baseline` on the same axes.

    python star_compare.py [star_log.jsonl ...]     # default: ./star_log.jsonl

Axes (Pareto): minimize wall_s, step_ms, watts, eval_err ; maximize psnr, n_gauss, matrix_util.
None on an axis = "not measured here", skipped in the comparison (partial dominance).
"""
import sys, json
from objective import pareto_front

COLS = [("tag", 22, "s"), ("step_ms", 9, ".1f"), ("psnr", 6, ".2f"), ("eval_err", 9, ".2e"),
        ("watts", 7, ".1f"), ("n_gauss", 8, "d"), ("matrix_util", 6, ".0f"), ("step", 6, "d")]


def _fmt(v, spec):
    if v is None:
        return "-"
    try:
        return format(v, spec)
    except (ValueError, TypeError):
        return str(v)


def _row(p):
    out = []
    for k, w, spec in COLS:
        v = p.get(k)
        if spec == "s":
            out.append(str(v if v is not None else "")[:w].ljust(w))
        else:
            out.append(_fmt(v, spec).rjust(w))
    return "  ".join(out)


def _header():
    return "  ".join((k[:w].ljust(w) if spec == "s" else k.rjust(w)) for k, w, spec in COLS)


def load(paths):
    pts = []
    for path in paths:
        try:
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        pts.append(json.loads(line))
        except FileNotFoundError:
            print(f"  (no such log: {path})")
    return pts


def energy_j(p):
    w, ms = p.get("watts"), p.get("step_ms")
    return None if w is None or ms is None else w * ms / 1e3


def main(argv):
    paths = argv[1:] or ["star_log.jsonl"]
    pts = load(paths)
    if not pts:
        print("no star points found — run a trainer with TT_STAR=1 or an instrumented probe first.")
        return
    print(f"\n{len(pts)} star point(s) from {', '.join(paths)}\n")
    print(_header())
    for p in pts:
        print(_row(p))

    front = pareto_front(pts)
    print(f"\nPARETO FRONT — {len(front)}/{len(pts)} non-dominated:")
    print(_header())
    for p in front:
        print(_row(p))

    # per-kernel-path summary: best (min) step_ms and its energy, grouped by tag
    print("\nBY KERNEL PATH (best step_ms per tag):")
    by_tag = {}
    for p in pts:
        by_tag.setdefault(p.get("tag", ""), []).append(p)
    for tag, group in sorted(by_tag.items()):
        best = min(group, key=lambda p: (p.get("step_ms") is None, p.get("step_ms") or 1e18))
        e = energy_j(best)
        print(f"  {tag:24s} n={len(group):4d}  best step_ms={_fmt(best.get('step_ms'),'.1f'):>9s}"
              f"  psnr={_fmt(best.get('psnr'),'.2f'):>6s}  eval_err={_fmt(best.get('eval_err'),'.2e'):>9s}"
              f"  energy/step={_fmt(e,'.2f'):>7s} J")


if __name__ == "__main__":
    main(sys.argv)
