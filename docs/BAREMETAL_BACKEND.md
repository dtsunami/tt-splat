# Bare-metal device backend (`TT_DEVICE_BAREMETAL`)

A tt-metal-free device training backend for tt-splat: the forward and backward run on the **Tensix**
grid and the optimizer (whiten-backward + un-sort + Adam) runs on the **x280** (L2CPU), all over
**tt-exalens with zero ttnn/tt-metal**. Params + Adam m/v live resident on the x280 across steps; the
host only orchestrates and computes the loss gradient. Built on the bhtop het flow — see
`~/bhtop/src/bhtop/het/README.md` and `~/bhtop/baremetal_plan.md`.

## How it plugs in
It's a drop-in peer of `DeviceResidentTrainer`: [`server/baremetal_resident.py`](../server/baremetal_resident.py)
implements the same host-loop contract (`.step(cam,gt,mask)->(loss,img)`, mutable `.adam.lr`, `.N`,
`.densify()`, the structural-edit + anti-NaN surface). `train_tt.run()` gates it behind
`TT_DEVICE_BAREMETAL=1` in the SAME device-resident loop:

```python
if USE_DEVICE_RESIDENT or USE_DEVICE_BAREMETAL:
    if USE_DEVICE_BAREMETAL:
        from baremetal_resident import BareMetalResidentTrainer
        dev = None                                   # exalens owns the chip — NO ttnn _device()
        trainer = BareMetalResidentTrainer(dev, P, lr=lr, ...)
    else:
        dev = _device(); trainer = DeviceResidentTrainer(dev, P, lr=lr, ...)
    # ... the shared loop drives either trainer unchanged ...
```

**Chip exclusivity:** exalens (cold-boot) and eager ttnn cannot co-own the chip, so the bare-metal
branch never creates a ttnn device — the trainer brings up its own Tensix + x280 substrate.

## Run
Prereq: the python env running tt-splat must have **`pyluwen`** (the ARC/AXI reset access the x280
bringup needs — ttexalens alone isn't enough). tt-metal's `python_env` ships without it:
```bash
uv pip install --python /home/starboy/tt-metal/python_env/bin/python3 pyluwen==0.8.5
```
Then (Stage-0 scale — cap the seed to K≤16 on a 16×16 tile):
```bash
tt-smi -r 0                                   # clean baseline (x280 bringup is one-shot per reset)
TT_MAX_POINTS=16 TT_SIZE=16 ttgs blackhole <ds> --device-baremetal --output <out>
#   or headless: TT_MAX_POINTS=16 TT_SIZE=16 TT_DEVICE_BAREMETAL=1 \
#                python server/train_tt.py --dataset <ds> --output <out> --steps 3
```
Do NOT run it alongside a ttnn / `--device-resident` job — exalens can't co-own the chip. On a real 3D
scene it RUNS end-to-end (construct → step → checkpoint) but won't reconstruct meaningfully yet: the
Stage-0 projection is orthographic-identity on `mean.xy` (the camera-projection gap, below). To see it
actually train, use the 2D standalone: `~/bhtop/.venv/bin/python ~/bhtop/scratchpad/test_baremetal_trainer.py 30`.

## Meta-parameters: how they're plumbed and updated
Per-param-group Adam LRs now live in **one config surface** read by both device paths:
`config/defaults.toml [train] lr_mean/lr_scale/lr_quat/lr_op/lr_sh` → `TrainConfig` → the `lr` dict in
`train_tt.run()`. From there:
- **ttnn path:** `DeviceAdam(lr=lr)`.
- **bare-metal path:** the trainer maps the `{mean,scale,quat,op,sh}` LRs onto the x280 kernel's 9 param
  slots `[gx,gy | a,b,c | op | c0,c1,c2]` and writes `lr[9]` + betas + bias-corrections into the x280
  **doorbell header** (`0x30005000`) every step, then rings the kernel. So **schedules update for free**:
  the host loop mutates `trainer.adam.lr["mean"]` (LR decay, scene-scale) and the next `.step()` pushes
  the new value through the header — no kernel rebuild. The x280 `opt_step.c` reads the hyperparameters
  from the header rather than hardcoding them.

## Stage 0 — scope and staged gaps
The substrate today is a 2D-Gaussian tile: **K ≤ 16 Gaussians, one 16×16 tile, flat RGB** (no
view-dependent SH), orthographic identity projection of `mean.xy`. This proves the **seam** + the
**meta-param plumbing** end-to-end on silicon (a small scene trains to ~34 dB). `.step()` raises a clear
error if handed a scene beyond the subset. The model gaps, each a staged follow-on:
1. **Camera projection** (3D→2D + covariance) on the x280 — extend `bhtop .../het/cb_whiten.c`.
2. **SH color** (view-dependent) — flat RGB today.
3. **Multi-tile binning** (which Gaussians touch which tile) — the proven x280 counting-sort.
4. **Densify-resize** — realloc resident params + m/v preserving survivors' momentum and the step
   counter (mirror `DeviceAdam.prune`/`set_param`); Stage 0 keeps N fixed.
