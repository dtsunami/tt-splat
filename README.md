# tt-splat

3D Gaussian Splatting **training** on Tenstorrent Blackhole — a self-contained pipeline with a browser
training dashboard (the `ttgs` CLI). Jump to [Install](#install) · [Quickstart](#quickstart).

- **[`docs/PROGRESS.md`](docs/PROGRESS.md) — START HERE: full milestone log (M0–M15), architecture,
  findings, and status.** Every algorithmic stage is proven on real Blackhole silicon or the right target.
- [`docs/ALGORITHM.md`](docs/ALGORITHM.md) + `algorithm.svg` — the pipeline map, annotated with current state.
- [`FEASIBILITY.md`](FEASIBILITY.md) — hardware/stack feasibility: pipeline→BH mapping, the walls
  (sort, **cross-core float scatter-add**, per-pixel alpha-blend), assets, and the path forward.
- [`docs/pathclear/`](docs/pathclear/) — minimal proven flows on real silicon, de-risking the machinery before
  the hard kernels.
  - `gaussian_fit.py` — **M0 (validated):** 1D Gaussian fit, on-device fp32 forward (SFPU `exp`) + Adam. `PATHCLEAR_OK`.
  - `gaussian2d_image.py` — **M1 (validated):** 2D anisotropic Gaussian → image fit via the conic (Σ⁻¹); per-pixel
    forward + analytic 2D grads + Adam on-device. PSNR 39.8 dB. `M1_OK`. Render: `m1_target_vs_recovered.png`.
  - `m2_local_accum.py` — **M2a-local (validated):** custom kernel via `ttnn.generic_op` — a baby RISC accumulates
    a stream of floats in L1 bit-exactly (4096 ✓). Proves the locality thesis's foundation + the custom-kernel vehicle.
  - `m2_scatter_gather.py` — **M2b (validated):** the backward scatter-add. N source cores `noc_inline_dw_write`
    partials into distinct inbox slots in a home tile's L1 → home drains+reduces. Bit-exact, **contention-free —
    no atomics, no `noc_accumulate`, no NoC wedge.** This is the gradient-accumulation design.
  - `m2_drain_ipc.py` — **IPC study:** baby RISCs have no FPU → float reduce = soft-float 60 cyc/elem; **fixed-point
    int32 + ×8 unroll = 3.1 cyc/elem (~19×).** Rule: accumulate gradients in int32, convert to float for Adam.
  - `m2_indexed_reduce.py` — **M2c (validated):** real backward `acc[gid]+=partial`. Sorted+segmented+×4-prefetch
    = 8.1 cyc/elem (vs 25 unsorted) → sort the inbox by gid.
  - `render_gaussians_2d.py` — **M3 forward rasterizer (validated):** 16 Gaussians, front→back α-blend on SFPU,
    **116 dB vs CPU golden.** `RASTER_OK`. Render: `render_golden_vs_device.png`.
  - `train2d_verify.py` — **confidence gate:** analytic blend-backward vs `torch.autograd`, all 7 params,
    **worst rel err 3.7e-16** (fp64). `VERIFY_OK`.
  - `train2d.py` — **M4 2D training loop (validated on silicon):** fwd render → MSE → backward → Adam, fitting a
    target. Gate: device grads == torch analytic (2e-7). **Loss 1.9e-3→1e-6, PSNR 53.6 dB.** `TRAIN2D_OK`.
    Render: `train2d_target_vs_fit.png`.
  - `sfpu_raster.py` — **M5 SFPU rasterizer (milestone 1, validated):** one Gaussian's alpha eval **fused into a
    single SFPU compute kernel** (conic + `exp_tile`, dst-register binary ops), reader→compute→writer via
    `generic_op`. 61 dB vs golden. `SFPU_RASTER_OK`. (perf path; next: blend loop + multi-tile.)
  - `bin_sort.py` — **M6 tile binning + depth sort (validated):** 3σ AABB → tile instances → sort by (tile,depth) →
    per-tile ranges, on a **general-purpose target** (host now; GPU-radix/x280 later). Verified vs brute force;
    host CPU ~6 M-inst/s (100k Gaussians = 77 ms, 1M = 0.9 s). `BIN_SORT_OK`. Resolves the two Tensix sort walls.
  - `sfpu_blend.py` — **M5 SFPU rasterizer (milestone 2, validated):** full front→back **blend loop fused in ONE
    compute kernel** (C/T accumulators persist in dst registers across N Gaussians). 41 dB vs golden. `SFPU_BLEND_OK`.
  - `sfpu_raster_multitile.py` — **M13 multi-tile device rasterizer:** full image across a Tensix **core grid**
    (1 tile/core, block-sharded), reusing M5's kernel. Validated 40.8 dB; **throughput scales with cores — 21→188
    Mpix/s (4→64 cores), 256² in 0.35 ms.** Telemetry: Mpix/s, Mblend/s, µs/tile.
  - `sfpu_raster_scaled.py` — **M14 culling + unbounded N:** batched dispatches with **persistent L1 C/T** accumulators;
    each core blends only its **culled** (M6-binned) Gaussians, batch-by-batch → **N unbounded** (B=16 the only compile
    cap). `fp32_dest_acc_en` → **74.7 dB**; cull 0.12× the blends. `SCALED_OK`. (Batched path is host-overhead-bound.)
  - `device_backward.py` — **M15 device backward (item 3 core, validated):** the reverse of the alpha-blend on device
    (suffix-color S, per-pixel grad products, per-Gaussian `ttnn.sum` reduce) → all 7 param grads, **matches host
    autograd to 2.5e-3** (the 0.2% is ttnn.sum's bf16 reduce; fp32 `reduce_tile` tightens it). `DEVICE_BWD_OK`.
  - `device_train_loop.py` — **M16 device training loop CLOSED:** integrated fwd render + M15 backward + Adam, all
    the per-pixel work on device, fitting a target. **Converges PSNR 17→72 dB.** `DEVICE_LOOP_OK`.
  - `train2d_densify.py` — **M7 densification (validated):** clone/split/prune on host (general-purpose target).
    Operators unit-verified; demonstrably helps — 3 blurry → 11 detailed Gaussians, **+18 dB** (24.6→43.0). `DENSIFY_OK`.
  - `train3d.py` — **M8 3DGS loop closed (validated):** 3D→2D EWA projection (mean + covariance Jacobian) + the 2D
    pipeline, multi-view training over synthetic cameras. Projection geometry verified; train 55.7 dB;
    **NOVEL-view PSNR 46.5 dB** (held-out pose → learned real 3D structure). `TRAIN3D_OK`.
  - `colmap_ingest.py` — **M9 COLMAP ingestion (validated vs canonical):** parse cameras/images/points3D → our
    `(Rv,tv,f,pp)` + Gaussian init. Checked against COLMAP's documented `qvec2rotmat` (1e-15) and **camera
    position = −Rᵀt** (1e-15); read-back cams reproduce renders (3e-32). `COLMAP_INGEST_OK`.
  - `prepare_data.py` — **M10 real-data front end:** accepts **`--video`** (ffmpeg frame-extract) **or `--images`**,
    runs COLMAP via pycolmap (no sudo) → text model (cameras/images/points3D).
  - `train_real.py` — **M10/M12 train 3DGS from COLMAP + images:** SH view-dependent color (`--sh 0..3`) + per-image
    masks (`--masks dir`, frames.json polygons) weighting the loss; inits from sparse points, held-out novel view,
    `--preview`. `--selftest` → `REAL_PIPE_OK` (SH train 50.9 dB; mask weighting machine-exact Δ=0).
- [`docs/`](docs/) — [`ALGORITHM.md`](docs/ALGORITHM.md) + `algorithm.svg`: the full training loop annotated with current state.

## Install

tt-splat installs into the **shared `~/.ttvenv`** — the single env the whole Blackhole stack uses
(built in [`tt-baremetal/INSTALL.md`](https://github.com/dtsunami/tt-baremetal)). It already has `torch`
+ `ttnn` from tt-metal, so this adds only light deps and never rebuilds ttnn. Plain `pip`, editable:

```bash
git clone https://github.com/dtsunami/tt-splat.git ~/tt-splat
cd ~/tt-splat
source ~/.ttvenv/bin/activate
pip install -e .                    # registers the `ttgs` CLI
pip install -e ~/tt-umd             # re-assert the D2H umd fork (tt-splat deps can pull stock tt-umd)
cp .env.example .env                # then edit TT_METAL_HOME etc.
```

The `ttgs` command lands at `~/.ttvenv/bin/ttgs` — activate `~/.ttvenv` (or put its `bin/` on `PATH`).
All examples below assume `ttgs` is on `PATH`.

> ⚠️ **Keep D2H alive:** the second line matters — if any dependency pulls the stock `tt-umd` wheel it
> silently drops device DMA from ~9.5 GB/s to ~2.6 MB/s. Re-run `pip install -e ~/tt-umd` (or
> `tt-baremetal/scripts/reassert-umd.sh`) after any install that touches tt-umd. See INSTALL.md §8/§10.

> The optional host gsplat reference path (`ttgs train`/`run`) + viser viewer (`ttgs view`) need extra deps:
> `VIRTUAL_ENV=~/tt-metal/python_env uv pip install -e '.[reference]'`. **Not needed for `ttgs blackhole`** —
> and `gsplat` may pull a different `torch`, so prefer a separate venv for it.

`.env` is loaded automatically on every run (it walks up from the current directory). See
[`.env.example`](.env.example) for every variable; the key ones are `TT_METAL_HOME` / `TT_METAL_RUNTIME_ROOT`
(your tt-metal tree) and the host-render budget knobs `TT_MAX_POINTS` / `TT_SIZE`.

## Quickstart

```bash
# 1. Verify the box: tt-smi on PATH, /dev/tenstorrent/0 present, TT_METAL_HOME set, ttnn importable
ttgs info

# 2. Train on the bundled sample scene (the corgi capture in work/scene)
ttgs blackhole work/scene                           # → open http://localhost:7860/training

# 3. Train on your own data
ttgs blackhole /path/to/your/colmap-dataset --output work/my_out --steps 4000
```

`ttgs info` prints a **Tenstorrent Blackhole** panel (device + driver + runtime checks) — run it first; every
row should be green before you train. `ttgs setup` prints the full dependency guide.

**CLI entry points** (`ttgs --help` for all):

| command | purpose |
|---|---|
| `ttgs info` | system + Blackhole device status (run this first) |
| `ttgs setup` | dependency / install guide |
| `ttgs blackhole <dataset>` | **the main run** — TT training dashboard (Render\|GT\|Diff, prune/densify/clamp, live metrics) |
| `ttgs sfm` / `ttgs extract` | data prep (COLMAP poses / video→frames) for your own captures |
| `ttgs view <splat.ply>` | open a finished `.ply` in the viser viewer |

**Bring your own capture** (COLMAP via `ttgs sfm`, or the pathclear helper):
```bash
ttgs extract clip.mp4 --output work/scene/frames     # video → frames (needs ffmpeg)
ttgs sfm work/scene/frames --output work/scene        # frames → COLMAP poses + sparse points (COLMAP, or the bundled pycolmap — no system install)
ttgs blackhole work/scene
```

### Get a benchmark dataset (Mip-NeRF 360)

`ttgs` trains from **COLMAP datasets** — a directory containing `images/` and `sparse/` (COLMAP poses).
The `work/nerf_data/<scene>` paths used throughout this README are **Mip-NeRF 360** scenes (that's where
`stump`, `garden`, `bicycle`, … come from). `work/` is **not committed**, so re-fetch it after a wipe:

```bash
cd ~/tt-splat
mkdir -p work/nerf_data
# 7 real scenes: bicycle bonsai counter garden kitchen room stump   (~12 GB zip)
wget wget http://storage.googleapis.com/gresearch/refraw360/360_v2.zip
unzip -q 360_v2.zip -d work/nerf_data && rm 360_v2.zip
ls work/nerf_data          # -> bicycle  bonsai  counter  garden  kitchen  room  stump
                           #    each scene has images/ + sparse/  (ready for ttgs)

ttgs blackhole work/nerf_data/stump --output work/stump_out    # → http://localhost:7860/training
```

> Extra scenes (`flowers`, `treehill`) are in `360_extra_v2.zip` at the same URL path. Any COLMAP
> dataset works — or make your own from video/images with **Bring your own capture** above.
> Project page + license: <https://jonbarron.info/mipnerf360/>.

### Under the hood / advanced

`ttgs blackhole` is a thin wrapper over [`server/serve_blackhole.py`](server/serve_blackhole.py), which stands up
the vendored `ttgs` FastAPI dashboard ([`ttgs/`](ttgs/), forked from arcgs; self-contained, no `PYTHONPATH` needed)
and routes the training stage to [`server/train_tt.py`](server/train_tt.py) — a drop-in `ttgs` training stage
(full `TrainingController` contract; **SH color** from `cfg.sh_degree` + **per-image masks** from frames.json;
writes standard 3DGS `splat.ply` — deg-3 = 3 f_dc + 45 f_rest).

Canonical env = the shared `~/.ttvenv` (torch + ttnn from the `~/tt-metal` tree). Custom kernels (`generic_op`)
need a one-time symlink the JIT include path omits on Blackhole:
`ln -sf api/dataflow/dataflow_api.h ~/tt-metal/tt_metal/hw/inc/dataflow_api.h`.

**Single-owner device:** if open fails with TLB/hugepage errors, kill whatever holds `/dev/tenstorrent/0`
(`/proc/driver/tenstorrent/0/pids`). NOTE on this host: comfy runs a live SDXL server on board p150 — the probe
avoids `import ttnn` so it won't contend; don't kill those PIDs blindly. Recover a wedged card with `tt-smi -r 0`.

The raw milestone scripts run directly too, e.g. `~/.ttvenv/bin/python docs/pathclear/gaussian_fit.py`.

## Status

**The full device-resident 3DGS training loop is closed and running at full resolution on Blackhole
silicon.** Beyond the M0–M16 pathclear milestones above (every algorithmic stage proven), the integrated
loop now runs entirely on the card and trains real captures end to end:

- **Device-resident loop (B→raster→A→D→C):** projection forward, M14 raster, fused backward, analytic
  projection backward, and Adam all run on the Blackhole with params + optimizer state resident (no host
  autograd, no per-step 3D-param readback). It drives the live dashboard; per-stage timings stream to
  `/training`.
- **Projection fusion:** the per-Gaussian projection forward/backward fused off the ttnn-op dispatch swarm
  (`docs/PROJECTION_FUSION_PLAN.md`).
- **Scale campaign → full resolution + millions (`docs/SCALE_CAMPAIGN_PLAN.md`):**
  - on-device **counting-bucket bin/sort** (`server/device_binsort.py`) — drop-in for the host `bin_and_sort`;
  - a **tile-block raster** (`server/raster_blocked.py`) that lifts the ~352px worker-grid cap to any
    resolution by looping blocks of ≤grid tiles (forward + backward, the M14/m17 kernels reused verbatim);
  - a vectorized arg-pack + the s4 in-kernel matmul reduce on the blocked backward.
  - **Validated on silicon: 1600px / 50k-Gaussian training, 1.4k+ iterations stable, loss descending.**

Run the scaled loop (densifies the seed up to N, trains at full res):
```bash
TT_TARGET_POINTS=50000 TT_MAX_POINTS=50000 TT_SIZE=1600 TT_DEVICE_RESIDENT=1 \
  ttgs blackhole work/scene --device-resident
# → http://localhost:7860/training
```

**Remaining — perf/scale follow-ons, not feasibility:** full GDDR param streaming (zero host arg-pack) +
`sgid`→DRAM (on-device sort past ~32k); a power-ramp guard wired into the resident loop (PSU dI/dt at
full-grid 1600px — `docs/pathclear/power_ramp.py` is the harness); on-device densification toward millions;
and an on-device sort for >1M Gaussians. The plans of record are `docs/SCALE_CAMPAIGN_PLAN.md` (full-res +
millions) and `docs/PERF_LOCALITY_PLAN.md` (data-locality / owner-reduce).



 TT_MAX_POINTS=50000 TT_SIZE=1600 TT_DEVICE_RESIDENT=1 ttgs blackhole work/nerf_data/stump --device-resident --output work/stump_test_res0

 TT_MAX_POINTS=50000 TT_SIZE=1600 TT_DEVICE_BAREMETAL=1 ttgs blackhole work/nerf_data/stump --device-baremetal --output work/stump_test_bm0


TT_MAX_POINTS=16 TT_SIZE=16 TT_DEVICE_BAREMETAL=1 ttgs blackhole work/nerf_data/stump --device-baremetal --output work/stump_bm_v0
 TT_MAX_POINTS=16 TT_SIZE=16 TT_DEVICE_BAREMETAL=1 ttgs blackhole work/nerf_data/stump --device-baremetal --output work/stump_bm_v0


# force root port to Gen4 (16 GT/s) and retrain: Set back to Gen5 with =5:F

sudo setpci -s 00:01.0 CAP_EXP+30.w=4:F     # Target Link Speed = Gen4  (use 3:F for Gen3)
sudo setpci -s 00:01.0 CAP_EXP+10.w=20:20   # set Retrain Link bit
cat /sys/bus/pci/devices/0000:01:00.0/current_link_speed   # expect "16.0 GT/s"


Rung 3 — Persistent SPIROM ChipLimits edit: RECOMMENDED, and reversible
This is the concrete path. The vdd_max the CMFW clamps against is FwTable.chip_limits.vdd_max, stored in the SPIROM boot-FS and loaded at boot.

Schema (from pyluwen.so, luwen_api::chip::blackhole::spirom_tables::fw_table): FwTable (9 fields: fw_bundle_version, chip_limits, feature_enable, fan_table, dram_table, chip_harvesting_table, pci0/1_property_table, eth_property_table) contains ChipLimits with: asic_fmax, vdd_max, vdd_min, voltage_margin, tdp_limit, tdc_limit, thm_limit, tdc_fast_limit, therm_trip_l1_limit, bus_peak_limit, asic_fmin. cmfwcfg is parsed as this FwTable (proto field 1 = fw_bundle_version) — /home/starboy/tt-umd/device/arc/blackhole_spi_tt_device.cpp:251-286.

pyluwen API on the PciChip/PciBlackhole (all confirmed in the .so):

decode_boot_fs_table(tag_name) → returns a mutable dict (tt_flash reads cmfwcfg["fw_bundle_version"] this way — /home/starboy/bhtop/.venv/.../tt_flash/chip.py:269-270)
get_spirom_table_spi_addr(tag_name), get_spirom_table_image_size(tag_name)
encode_and_write_boot_fs_table(message, tag_name) (re-encodes proto + recomputes the boot-FS FD checksum)
spi_read(addr, data), spi_write(addr, data) (raw bytes; luwen wraps SPI unlock/lock internally — the .so contains "Failed to unlock spi"/"Failed to lock spi", matching the C++ SPI_UNLOCK 0xC2/SPI_LOCK 0xC3 since fw 19.0 in blackhole_spi_tt_device.cpp:183-249)
Which table holds the active 900 mV — determine empirically first. There are three candidate tables in precedence order:

cmfwcfg = firmware default FwTable
ccfgovra / ccfgovrb = field config-override banks that firmware decodes ON TOP OF cmfwcfg at boot (this is the sanctioned override mechanism used by tt-mod; firmware validates them by an internal cksum word, ignoring the FD data_crc) — /home/starboy/bhtop/.venv/.../tt_flash/blackhole.py:110-144
boardcfg = board-specific FwTable, preserved across FW flashes — tt_flash/blackhole.py:37-107
Decode all four and see which populates chip_limits.vdd_max = 900; edit that one (and if an override bank sets it, editing cmfwcfg alone will be masked).

Reversible procedure (per chip):

Back up raw bytes (do this before anything): addr = chip.get_spirom_table_spi_addr("cmfwcfg"); size = chip.get_spirom_table_image_size("cmfwcfg"); orig = bytearray(size); chip.spi_read(addr, orig) → save orig, addr to a file. Repeat for boardcfg/ccfgovra/ccfgovrb if they carry the limit.
Edit: t = chip.decode_boot_fs_table("cmfwcfg"); t["chip_limits"]["vdd_max"] = 1000 (optionally bump asic_fmax for the higher-freq points; leave voltage_margin alone). chip.encode_and_write_boot_fs_table(t, "cmfwcfg").
Note: 900 (0x384) and 1000 (0x3E8) are both 2-byte protobuf varints, so encoded length is unchanged → in-place, no FD spi_addr/image_size shift; encode_and_write recomputes the additive FD checksum (tt_flash/blackhole.py:19-34, boot_fs.py:109-127).
Apply: warm reset (tt-smi -r 0) so CMFW reloads the table from SPI. Verify via get_telemetry().vdd_limits >> 16 == 1000, then force_vdd up to 1000 in ≤40 mV steps.
Restore (reversible): chip.spi_write(saved_addr, saved_orig_bytes) then warm reset; telemetry should read vdd_max = 900 again. (Or re-decode/set 900/re-encode.)
Risks to flag:

A corrupt/invalid cmfwcfg can block boot — keep the raw backup; the re-encode must produce a valid checksum (pyluwen handles this, but verify by reading back with spi_read and comparing before reset — mirror tt_flash's perform_verify, flash.py:308-322).
Confirm pyluwen's spi_write/encode_and_write actually unlocked SPI (fw ≥ 19.0 needs 0xC2/0xC3). If a write silently no-ops, send arc_msg(0xAA00|0xC2) before / 0xAA00|0xC3 after, or read-back-verify.
vdd_max = 1000 only lifts the voltage clamp; tdc/tdp/thm clamps still apply. 1000 mV ≪ 1.3 V TSMC-6nm process max = electrically safe.
Persistent across resets and (for boardcfg/ccfgovr) across FW reflashes — remember to restore when the Vmin campaign ends.











# ── ttnn resident (aligned) ──
TT_FAIR=1 TT_DEVICE_RESIDENT=1 TT_MAX_POINTS=50000 TT_SIZE=1600 \
  ttgs blackhole work/nerf_data/stump --device-resident --output work/cmp_ttnn

# ── bare-metal het (aligned) — start after the ttnn run stops ──
TT_FAIR=1 TT_DEVICE_BAREMETAL=1 TT_MAX_POINTS=50000 TT_SIZE=1600 \
  ttgs blackhole work/nerf_data/stump --device-baremetal --output work/cmp_bm