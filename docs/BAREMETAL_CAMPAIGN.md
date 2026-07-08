# Bare-Metal tt-splat Campaign

*Consolidated plan — 2026-07-07. The tt-splat `--device-baremetal` path (x280 + Tensix, no ttnn/tt-metal
in the compute) is proven end-to-end at modest scale; this is the plan to make it full-scale and fully-plumbed.*

---

## STATUS — device-validated 2026-07-07 (this campaign session)

| WS | State | Evidence / note |
|---|---|---|
| **W0** commit | ✅ DONE | both repos committed (bhtop `cmd10 + goldens`; tt-splat goldens import + this doc). scratchpad untracked. |
| **W1** DMA readback | ✅ DONE + SILICON | version-matched **0.9.6 self-contained** tt_umd in the tt-metal env (`~/tt-umd/tt_umd-096-selfcontained.*.so`; orig backed up). `grid_engine` `ctx.use_4B_mode=False` (gated `TT_DMA_READBACK`). Measured p150a: `read_params(256×14)` **0.8 ms DMA vs 6.9 ms register = 8.4×, bit-exact**. |
| **W2** stage telemetry | ✅ DONE + SILICON | `engine.last_timing {gt_up,proj,orch10,adam}` → `step_log` → dashboard `/state` `stage_timings` (verified live). |
| **W3** scale-up | ✅ plumbing validated | real corgi 800pts@128px/300st (PSNR 15.6) & 1500pts@160px/700st, no crash/NaN, exports ply/splat/renders. **PSU→1200W retires the dI/dt reboot gate** — ramp freely. CAVEAT: ≤700-step runs are EARLY-training (sparse splat cloud, not a finished corgi — 3DGS needs thousands of steps); this validates the path scales+trains, not final quality. |
| **W4** render profile | ✅ coarse | `orch10` (on-device bin+dispatch+render) = **66–77% of the step** (66 ms of 100 ms @1500/160). Finer intra-`orch10` split (produce_ops/produce_pix vs x280↔Tensix NoC vs Tensix compute) needs cycle-counter probes in het_x280.c's cmd10 loop + kernel T_END — NOT done. |
| **W5** pose-opt | ✅ backend + SILICON | `grid_engine.read_screen()` reconstructs `(u,v,zc,du,dv,valid)` from GDDR (PUB + gacc0 + GACC_X harts), no kernel change; on silicon 256/256 valid, finite `du,dv`. e2e efficacy unproven (the ttnn pose-opt itself is murky — suspected FRONTEND, per Dan). |
| **W5** densify | ⚠️ resize validated; benefit unresolved | in-place `resize`/`read_moments`/`set_moments` (N runtime on x280, no reboot) + densify/prune/cull/spawn wired; on silicon 256→274 grow + finite continuation, and on the corgi densify fired (1500→1477 grow/prune). BUT whether sustained densify is a **net training win is UNRESOLVED**: the corgi runs were all early-training (PSNR 8–13, far from converged) so the signal is noise, and a densify-on-vs-off A/B was inconclusive (the off run crawled/anomalous). The resize *mechanism* is validated; the regression's likely cause is **densifying TOO EARLY** — default `densify_from=500` fires before the geometry has settled, and densify is finicky about that (Dan). Re-eval = long warmup FIRST (let structure form), THEN densify from a much later step. Not a resize/momentum bug — a schedule one. |
| **W5** SH (view-dep) | ⛔ scoped | on-device x280-C port of ttnn `project_color`/`_backward` (ZERO Tensix-LLK change, compile-checkable), widen buffer to 11+3(deg+1)². L effort + a flat-RGB→raw-SH **convention change** that reworks the just-landed `_P_to_14`/`_14_to_P`/densify. Deferred (silicon-gated, would destabilize validated work). |
| **W5** display render | ⛔ scoped | needs a persistent GDDR framebuffer (Tensix render-kernel change; render is currently consumed into grads). Highest risk, lowest value — host `_preview` already works and is now DMA-fast. Deferred. |
| **Dynamic GDDR map** | ✅ DONE + SILICON | Was FIXED → capped N≈3912 / images ~1 MP; beyond that the param+moment+coeff chain and the big target image overran each other + the worker banks = **silent corruption** (the stump 50000/1600 run: loss 3.8e13, black render, gap1 exp-overflow reading back garbage). `het_x280.c::lay()` + `grid_engine.py::_layout()` now compute region bases in LOCKSTEP from (N,IMGW,IMGH,W,NH): param chain + gacc_x + current target image grow DYNAMIC from PARAM; worker/bin/view banks moved to FIXED HIGH bases (0x60M+) so densify-resize can't move them (conductor CFG stays valid). Ceiling **~2M @1600px** + loud over-capacity guard. Validated on silicon: small-N regression **bit-identical**; N=16000@512 mse 0.123 converging; **stump 32049@1600: loss 3.8e13 → 0.08** (the user's exact config, fixed). |

---

## Where we are (PROVEN on silicon)

- **Full bare-metal path is WIRED + TRAINING end-to-end:**
  `ttgs blackhole --device-baremetal` → `server/baremetal_resident.py::BareMetalResidentTrainer`
  → `bhtop.het.grid_engine.HetGridEngine` → corgi (`work/scene`) on Blackhole.
  Proven: **128×96, 300 gaussians, 6 workers, NH=4, past step 800, healthy (no NaN)**. Dashboard at `:7860`.
- **`cmd=10` on-device orchestrator (het_x280.c):** the x280 does projection (cmd2), the **on-device tile bin
  in DOUBLE precision** (`do_device_bin` — fixed the real bug: float32 `det=a*c−b*b` cancellation, NOT sqrt),
  and the **autonomous batch-dispatch loop over occupied tiles**; Adam across the grid (cmd1). Host issues
  **3 doorbells/step + reads a scalar loss** — no per-tile/per-gaussian host transfers. **Validated bit-exact**
  vs the host-bin path (loss + occ identical).
- **Env:** the bare-metal path runs in `~/tt-metal/python_env` (that's where `ttgs` lives). `bhtop` is now
  **`uv pip install --no-deps -e` editable-installed** there; goldens live in the `bhtop.goldens` package.

## Integration audit — the seams (2026-07-07)

| Seam | Status | Detail |
|---|---|---|
| **Camera / pose (forward)** | ✅ | Real per-view pinhole: `_cam16` → `engine.step(cam16)`. Multi-view poses flow through. |
| **Pose optimization** | ⚠️ off | `last_screen=None` → pose loop skips; needs an on-device screen readback. |
| **Telemetry (loss/PSNR/img)** | ✅ | `step()`→`(mse,img)`, `step_log=[{step,tiles,sse}]` drive the dashboard metrics + Render\|GT\|Diff. |
| **Telemetry (per-stage)** | ⚠️ dropped | `engine.last_timing={gt_up,proj,orch10,adam}` is computed but NOT forwarded → no stage breakdown on the dashboard. |
| **DMA readback of gaussians** | ❌ | See below — masked latent bug. |

**DMA readback detail:** there is **no device→host render readback** (render is consumed into grads on-device);
the dashboard "Render" panel is a **host re-projection**, so the only readback is `read_params()` (all N×14
gaussian params) — run **every step** for the preview (+ PLY/checkpoints). It is NOT DMA-accelerated:
- `ttexalens.can_use_dma` in the tt-metal env **is** patched to allow BH ✅
- but that env's `tt_umd` **still throws** `"D2H DMA transfer is not supported on Blackhole"` (the D2H `.so` was
  never installed there) ❌
- `use_4B_mode` is **on** (default), which chops reads below the DMA threshold → `dma_read_from_device` is never
  actually called → no crash, but the **register path (~2.6 MB/s)**.
- **Footgun:** flipping `use_4B_mode=False` without fixing the `.so` → the readback throws → trainer crashes.

## Perf frontier

`grid_engine` step is now **render-bound, not host-bound** (~57 ms/tile at the tested scales). `cmd=10` got the
host out of the orchestration loop; the 100 ms target is now a **render-throughput** problem (per-tile
x280↔Tensix round-trip + Tensix compute), not a host-relay one.

---

## Campaign workstreams (prioritized)

### W0 — Stabilize + commit (DO FIRST)
- Commit the uncommitted work so a restart doesn't lose it:
  - **bhtop** (`main`): `het/grid_engine.py` (cmd10 wiring + render-boot + `bhtop.goldens` import),
    `kernels/x280/het/het_x280.c` (`do_device_bin` double bin + `cmd=10` + `WORKERS_A`), and
    **`git add src/bhtop/goldens/`** (new package, currently untracked). `train_fused_instrumented.py` (DMA
    telemetry) too.
  - **tt-splat** (`main`): `server/baremetal_resident.py` (goldens import).
- `baremetal` backup branches already exist in both repos (Gemini).
- Stop the running dashboard + `tt-smi -r 0` before the restart (exalens can't co-own the chip).

### W1 — DMA readback plumbing (tt-metal env) — highest value
- **Install a version-matched D2H `tt_umd` into `~/tt-metal/python_env`** — NOT a naive `.so` copy (that env's
  `.so` is a different build, 6.8 MB vs the 633 KB dynamically-linked build). Do the same **backport onto the
  env's tt_umd version** that worked for the bhtop venv (0.9.6), then `uv pip install --no-deps` it.
- Set `ctx.use_4B_mode = False` in `grid_engine` (or the trainer).
- Result: `read_params()` (per-step preview + PLY) becomes one ~9.5 GB/s DMA read instead of thousands of 4-byte
  register reads — and it removes the crash-if-4B-off footgun. Matters increasingly as N grows.

### W2 — Stage telemetry to the dashboard
- Fold `engine.last_timing` into `baremetal_resident.step_log` so the dashboard shows where the step time goes
  (proj / bin+dispatch / adam), matching the ttnn flow's per-stage view.

### W3 — Scale-up (PSU-aware)
- Gradually raise `TT_MAX_POINTS` + `TT_SIZE` toward the full corgi. Watch the PSU dI/dt (12 workers @ 1600px was
  profiled power-safe; ramp workers, don't blast). Watch PSNR sharpen on the dashboard.

### W4 — Render throughput (the road to 100 ms)
- Profile the ~57 ms/tile: split x280 `produce_ops`/`produce_pix` vs the x280↔Tensix NoC round-trip vs the Tensix
  render compute. Attack the dominant term (candidates: batch more rings/tile per dispatch, widen the worker grid,
  cut the produce cost). This is the real frontier now.

### W5 — Model-parity gaps
- **Pose-opt** — needs the on-device screen readback (which also unlocks a real device→host render path).
- **Densify-resize** — Stage 1 is fixed N; add momentum-preserving grow/prune on the grid.
- **View-dependent SH** — currently DC-only flat RGB.
- **On-device display render** — replace the host re-projection preview.

---

## Key file map
- Trainer integration: `tt-splat/server/baremetal_resident.py`, `tt-splat/server/train_tt.py`
  (`USE_DEVICE_BAREMETAL`), `tt-splat/ttgs/cli.py` (`--device-baremetal`).
- Engine: `bhtop/src/bhtop/het/grid_engine.py` (`HetGridEngine`; `TT_ONDEV_ORCH`, `_het(timeout=)`).
- Kernel: `bhtop/src/bhtop/kernels/x280/het/het_x280.c` (`cmd=10`, `do_device_bin`, `cmd9_slice`, `WORKERS_A`).
- Goldens: `bhtop/src/bhtop/goldens/` (`gap1_proj_golden`, `gap2_bin_golden`).
- DMA source of truth: `~/tt-umd` (D2H `blackhole_dma_transfer.cpp`); memory `bh-exalens-dma-wall`.
- Run: `TT_MAX_POINTS=… TT_SIZE=… TT_DEVICE_BAREMETAL=1 ttgs blackhole work/scene --device-baremetal` (tt-metal env).
