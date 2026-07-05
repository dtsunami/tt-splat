#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
kernel_registry.py — single source of truth for WHICH engine evaluates each pipeline site.

The int-matmul work lights up the Tensix MATRIX engine (idle ~91% of the step) in place of the
SFPU vector engine at the eval sites. A star point is only meaningful if it records which engine
actually ran: an `intmm`-tagged run that secretly executed SFPU corrupts the Pareto analysis. So
this module reads the env knobs and reports the ACTIVE path per site, refusing to claim `intmm`
for a site whose int-matmul kernel is not yet wired into the live loop.

    TT_INTMM_RASTER=1    raster forward eval    (Gaussian conic/exponent)
    TT_INTMM_PROJECT=1   projection fwd/bwd contractions (B + D stages)
    TT_INTMM_BACKWARD=1  raster backward eval-Jacobian

Setting a knob tags the run `intmm` for that site ONLY once the site appears in WIRED below; until
then the knob is 'requested-but-inert' and `warn_inert()` says so once, so nobody mistakes intent
for measurement.
"""
import os

SITES = ("raster", "project", "backward")

# Sites whose int-matmul kernel is actually wired into the live resident loop today.
# 'backward': the direction-B affine 3-limb int-matmul exponent feeds fused_backward.py's
# Stage-4 grid backward (validated on silicon: proto_intmm_backward_grid.py, grads <2e-2).
# Gated by TT_INTMM_BACKWARD; the default SFPU path is untouched when the knob is unset.
WIRED = frozenset({"backward"})

_ENV = {"raster": "TT_INTMM_RASTER", "project": "TT_INTMM_PROJECT", "backward": "TT_INTMM_BACKWARD"}
_TRUTHY = {"1", "true", "True", "on", "yes"}


def requested(site: str) -> bool:
    """Did the operator ask for int-matmul at this site (env knob set)?"""
    return os.environ.get(_ENV[site], "0") in _TRUTHY


def active(site: str) -> str:
    """The engine that WILL run this site: 'intmm' only if requested AND wired, else 'sfpu'."""
    return "intmm" if (site in WIRED and requested(site)) else "sfpu"


def active_paths() -> dict:
    """{site: 'sfpu'|'intmm'} for every site — the honest kernel_path for a star vector."""
    return {s: active(s) for s in SITES}


def requested_but_inert() -> list:
    """Sites the operator requested int-matmul for that are not yet wired (so still run SFPU)."""
    return [s for s in SITES if requested(s) and s not in WIRED]


def path_tag(paths: dict | None = None) -> str:
    """Compact star-vector label: 'sfpu-baseline', or e.g. 'intmm:raster+project'."""
    paths = paths or active_paths()
    on = [s for s in SITES if paths.get(s) == "intmm"]
    return "intmm:" + "+".join(on) if on else "sfpu-baseline"


# Entry point the training loop imports (device_resident.py). Alias of path_tag over active_paths().
get_active_tag = path_tag


def warn_inert(printer=print) -> None:
    """One-line honesty notice when a knob is set but its kernel isn't wired live yet."""
    inert = requested_but_inert()
    if inert:
        printer(f"  [kernel_registry] int-matmul requested for {inert} but not wired into the live "
                f"loop — running SFPU and tagging '{path_tag()}' (not intmm) to keep the star honest.")


if __name__ == "__main__":
    print("SITES        :", SITES)
    print("WIRED        :", set(WIRED) or "{} (int-matmul only in scratchpad probes so far)")
    print("active_paths :", active_paths())
    print("path_tag     :", path_tag())
    warn_inert()
