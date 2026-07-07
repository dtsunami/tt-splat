#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# A/B the LIVE fused_backward_grid: shipped SFPU Stage-4 vs the new int-matmul path, same scene.
# SFPU-S4 is the trusted/shipped baseline; if int-matmul grads match it, the live wire is correct.
#   TT_INTMM_BACKWARD unset -> sfpu ;  =1 -> intmm  (this harness runs both in one process)
import sys, os, math
from pathlib import Path
import numpy as np, torch, ttnn
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
import kernel_registry, importlib
import fused_backward as fb

TS = 32


def scene(ntx, nty, per_tile, seed=3):
    g = torch.Generator().manual_seed(seed)
    cx, cy, a, b, c, op = [], [], [], [], [], []
    col = [[], [], []]
    tile_lists = [[] for _ in range(ntx * nty)]
    n = 0
    for ty in range(nty):
        for tx in range(ntx):
            ox, oy = tx * TS, ty * TS
            for _ in range(per_tile):
                cx.append(ox + 4 + float(torch.rand(1, generator=g)) * 24)
                cy.append(oy + 4 + float(torch.rand(1, generator=g)) * 24)
                s1 = 3 + float(torch.rand(1, generator=g)) * 4; s2 = 3 + float(torch.rand(1, generator=g)) * 4
                th = float(torch.rand(1, generator=g)) * math.pi
                ct, st = math.cos(th), math.sin(th); R = torch.tensor([[ct, -st], [st, ct]])
                M = torch.inverse(R @ torch.diag(torch.tensor([s1 ** 2, s2 ** 2])) @ R.T)
                a.append(float(M[0, 0])); b.append(float(M[0, 1])); c.append(float(M[1, 1]))
                op.append(0.4 + float(torch.rand(1, generator=g)) * 0.4)
                for ch in range(3):
                    col[ch].append(0.3 + float(torch.rand(1, generator=g)) * 0.6)
                tile_lists[ty * ntx + tx].append(n); n += 1
    arr = lambda x: np.asarray(x, dtype=np.float64)
    return (arr(cx), arr(cy), arr(a), arr(b), arr(c), arr(op), [arr(col[i]) for i in range(3)], tile_lists)


def run(dev, mode, ntx, nty, per_tile):
    cxv, cyv, av, bv, cv, opv, colv, tile_lists = scene(ntx, nty, per_tile)
    Wp, Hp = ntx * TS, nty * TS
    gi = np.random.RandomState(0).rand(Hp, Wp, 3).astype(np.float64)
    Tfin = np.ones((Hp, Wp), dtype=np.float64)
    os.environ["TT_INTMM_BACKWARD"] = "1" if mode == "intmm" else "0"
    importlib.reload(kernel_registry); importlib.reload(fb)      # re-read the gate
    geomg, colg = fb.fused_backward_grid(dev, cxv, cyv, av, bv, cv, opv, colv,
                                         tile_lists, ntx, nty, Wp, Hp, gi, Tfin, stage="s4")
    return geomg, colg


def main():
    ntx = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    nty = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    per = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    dev = ttnn.open_device(device_id=0)
    try:
        gs, cs = run(dev, "sfpu", ntx, nty, per)
        gi_, ci_ = run(dev, "intmm", ntx, nty, per)
        # compare grads: intmm vs shipped sfpu-S4
        scale = max(max(abs(gs[k]).max() for k in gs), max(abs(cs[i]).max() for i in range(3)), 1e-9)
        worst, ww = 0.0, ""
        for k in gs:
            e = float(np.abs(gi_[k] - gs[k]).max()) / scale
            if e > worst: worst, ww = e, k
        for i in range(3):
            e = float(np.abs(ci_[i] - cs[i]).max()) / scale
            if e > worst: worst, ww = e, f"col{i}"
        tag = "OK " if worst < 2e-2 else "FAIL"
        print(f"[{tag}] LIVE fused_backward_grid intmm-vs-sfpuS4  grid {ntx}x{nty} per_tile={per}  "
              f"worst_rel={worst:.2e} @{ww}  (gate 2e-2)")
        print("LIVE_OK" if worst < 2e-2 else "LIVE_FAIL")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
