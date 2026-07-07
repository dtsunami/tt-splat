#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# proto_intmm_backward_fused — the int-matmul BACKWARD, integrated. STATUS: bring-up.
#
# Direction B (affine 3-limb, the prototyped winner) produces the Gaussian exponent on the MATRIX engine;
# the SFPU backward then consumes that exponent instead of recomputing power=a·dx²+2b·dxdy+c·dy². The ONLY
# new C++ vs proto_refuse (proven SFPU-grads + matmul-reduce in one kernel): the per-gaussian exponent is
# LOADED from an input CB (cb3) rather than built from the conic. dx,dy are still computed (the 7 grads
# need them). Everything downstream (exp, 7 grads, S/T recurrence, matmul-ones reduce) is unchanged.
#
# Two dispatches here (fusing PHASE-0 into the single kernel is the next optimization):
#   D1: affine 3-limb int-matmul (proto_intmm_exp_affine, proven 1e-4) -> exponent tiles [K,32,32]
#   D2: this backward kernel reads exponent tiles -> 7 grads
# Validate MODE:
#   exact     — feed the exact exponent (isolates the kernel plumbing change from matmul error)
#   intmm     — feed the affine-3limb device exponent (the real end-to-end int-matmul backward)
#   python scratchpad/proto_intmm_backward_fused.py [exact|intmm] [K]

import sys, os, struct, math
from pathlib import Path
import torch, ttnn
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scratchpad.proto_intmm_exp_affine import scene, golden_exponent, affine_operands, n_limb  # direction-B eval

HOME = (1, 1)
TS = 32


def f2u(x): return struct.unpack("<I", struct.pack("<f", float(x)))[0]

# READER: px,py,dLdC (cb0/1/2) + S0/Tfinal (cb24/25) + ones (cb5) once; K exponent tiles (cb3, one/gaussian);
# S/T recurrence (cb26/27 -> cb24/25) as in proto_refuse.
READER = r"""
#include "dataflow_api.h"
void kernel_main() {
    uint32_t sx=get_arg_val<uint32_t>(0), sy=get_arg_val<uint32_t>(1);
    uint32_t px=get_arg_val<uint32_t>(2), py=get_arg_val<uint32_t>(3), dl=get_arg_val<uint32_t>(4);
    uint32_t tf=get_arg_val<uint32_t>(5), sz=get_arg_val<uint32_t>(6), nb=get_arg_val<uint32_t>(7), K=get_arg_val<uint32_t>(8);
    uint32_t ones=get_arg_val<uint32_t>(9), so=get_arg_val<uint32_t>(10), to=get_arg_val<uint32_t>(11), ex=get_arg_val<uint32_t>(12);
    cb_reserve_back(0,1); noc_async_read(get_noc_addr(sx,sy,px), get_write_ptr(0), nb);
    cb_reserve_back(1,1); noc_async_read(get_noc_addr(sx,sy,py), get_write_ptr(1), nb);
    cb_reserve_back(2,1); noc_async_read(get_noc_addr(sx,sy,dl), get_write_ptr(2), nb);
    cb_reserve_back(24,1); noc_async_read(get_noc_addr(sx,sy,sz), get_write_ptr(24), nb);
    cb_reserve_back(25,1); noc_async_read(get_noc_addr(sx,sy,tf), get_write_ptr(25), nb);
    cb_reserve_back(5,1);  noc_async_read(get_noc_addr(sx,sy,ones), get_write_ptr(5), nb);
    noc_async_read_barrier();
    cb_push_back(0,1); cb_push_back(1,1); cb_push_back(2,1); cb_push_back(24,1); cb_push_back(25,1); cb_push_back(5,1);
    for (uint32_t g=0; g<K; g++) {                     // stream exponent tile g (contiguous in L1: ex + g*nb)
        cb_reserve_back(3,1); noc_async_read(get_noc_addr(sx,sy,ex + g*nb), get_write_ptr(3), nb);
        noc_async_read_barrier(); cb_push_back(3,1);
    }
    for (uint32_t g=1; g<K; g++) {                     // S/T recurrence
        cb_wait_front(26,1); cb_wait_front(27,1);
        cb_reserve_back(24,1); noc_async_read(get_noc_addr(sx,sy,get_read_ptr(26)), get_write_ptr(24), nb);
        cb_reserve_back(25,1); noc_async_read(get_noc_addr(sx,sy,get_read_ptr(27)), get_write_ptr(25), nb);
        noc_async_read_barrier();
        cb_push_back(24,1); cb_push_back(25,1);
        cb_pop_front(26,1); cb_pop_front(27,1);
    }
    cb_wait_front(26,1); cb_wait_front(27,1);
    noc_async_write(get_read_ptr(26), get_noc_addr(sx,sy,so), nb);
    noc_async_write(get_read_ptr(27), get_noc_addr(sx,sy,to), nb);
    noc_async_write_barrier();
    cb_pop_front(26,1); cb_pop_front(27,1);
}
"""

# COMPUTE: proto_refuse, but the exponent (d12) is LOADED from cb3 instead of built from a,b,c.
COMPUTE = r"""
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#define NHALF 0xBF000000u
#define NEG2  0xC0000000u
#define TWO   0x40000000u
#define NEG1  0xBF800000u
#define ONE   0x3F800000u
void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    cb_wait_front(0,1); cb_wait_front(1,1); cb_wait_front(2,1); cb_wait_front(5,1);
    for (uint32_t g=0; g<K; g++) {
        uint32_t b0=g*8;
        uint32_t cx=get_arg_val<uint32_t>(b0+0), cy=get_arg_val<uint32_t>(b0+1), a=get_arg_val<uint32_t>(b0+2);
        uint32_t twob=get_arg_val<uint32_t>(b0+3), c=get_arg_val<uint32_t>(b0+4), op=get_arg_val<uint32_t>(b0+5),
                 col=get_arg_val<uint32_t>(b0+6), bb=get_arg_val<uint32_t>(b0+7);
        cb_wait_front(24,1); cb_wait_front(25,1); cb_wait_front(3,1);
        // ===== PHASE A: SFPU arithmetic — exponent LOADED from cb3 (int-matmul), grads unchanged =====
        init_sfpu(0,16); binop_with_scalar_tile_init(); copy_dest_values_init();
        recip_tile_init(); exp_tile_init(); mul_binary_tile_init(); add_binary_tile_init();
        cb_reserve_back(8,1); cb_reserve_back(9,1); cb_reserve_back(10,1); cb_reserve_back(11,1);
        cb_reserve_back(12,1); cb_reserve_back(13,1); cb_reserve_back(14,1);
        cb_reserve_back(26,1); cb_reserve_back(27,1);
        tile_regs_acquire();
        copy_tile_init(24); copy_tile(24,0,10);
        copy_tile_init(25); copy_tile(25,0,11);
        copy_tile_init(0); copy_tile(0,0,0); sub_unary_tile(0, cx);   // d0=dx (grads need it)
        copy_tile_init(1); copy_tile(1,0,1); sub_unary_tile(1, cy);   // d1=dy
        copy_tile_init(3); copy_tile(3,0,12);                         // d12 = exponent (already -½|v|²)
        exp_tile(12);                                                 // gexp
        copy_dest_values(12,13); mul_unary_tile(13,op);
        copy_dest_values(13,14); mul_unary_tile(14,NEG1); add_unary_tile(14,ONE); recip_tile(14);
        mul_binary_tile(11,14,11);
        copy_dest_values(11,15); mul_binary_tile(15,13,15);
        copy_dest_values(11,2); mul_unary_tile(2,col);
        copy_dest_values(10,3); mul_binary_tile(3,14,3);
        sub_binary_tile(2,3,2);
        copy_dest_values(15,3); mul_unary_tile(3,col); add_binary_tile(10,3,10);
        copy_tile_init(2); copy_tile(2,0,3); mul_binary_tile(2,3,2);
        mul_binary_tile(2,12,4);
        mul_binary_tile(2,13,2); mul_unary_tile(2,NHALF);
        mul_binary_tile(3,15,3);
        mul_binary_tile(0,0,5); mul_binary_tile(5,2,5);
        mul_binary_tile(1,1,7); mul_binary_tile(7,2,7);
        mul_binary_tile(0,1,6); mul_unary_tile(6,TWO); mul_binary_tile(6,2,6);
        copy_dest_values(0,8); mul_unary_tile(8,a); copy_dest_values(1,12); mul_unary_tile(12,bb);
        add_binary_tile(8,12,8); mul_unary_tile(8,NEG2); mul_binary_tile(8,2,8);
        copy_dest_values(0,9); mul_unary_tile(9,bb); copy_dest_values(1,12); mul_unary_tile(12,c);
        add_binary_tile(9,12,9); mul_unary_tile(9,NEG2); mul_binary_tile(9,2,9);
        tile_regs_commit(); tile_regs_wait();
        pack_tile(3,8); pack_tile(4,9); pack_tile(5,10); pack_tile(7,11);
        pack_tile(6,12); pack_tile(8,13); pack_tile(9,14);
        pack_tile(10,26); pack_tile(11,27);
        tile_regs_release();
        cb_push_back(8,1); cb_push_back(9,1); cb_push_back(10,1); cb_push_back(11,1);
        cb_push_back(12,1); cb_push_back(13,1); cb_push_back(14,1);
        cb_push_back(26,1); cb_push_back(27,1);
        cb_pop_front(3,1);
        // ===== PHASE B: matrix-engine ones-matmul reduce (unchanged from proto_refuse) =====
        compute_kernel_hw_startup<SrcOrder::Reverse>(5, 8, 6);
        for (uint32_t j=0; j<7; j++) {
            uint32_t src=8+j, out=16+j;
            cb_wait_front(src,1);
            matmul_init(5, src);
            cb_reserve_back(6,1);
            tile_regs_acquire();
            matmul_tiles(5, src, 0, 0, 0);
            tile_regs_commit(); tile_regs_wait();
            pack_tile(0, 6);
            tile_regs_release();
            cb_push_back(6,1);
            cb_wait_front(6,1);
            matmul_init(6, 5);
            cb_reserve_back(out,1);
            tile_regs_acquire();
            matmul_tiles(6, 5, 0, 0, 0);
            tile_regs_commit(); tile_regs_wait();
            pack_tile(0, out);
            tile_regs_release();
            cb_push_back(out,1);
            cb_pop_front(6,1);
            cb_pop_front(src,1);
        }
        cb_pop_front(24,1); cb_pop_front(25,1);
    }
    cb_pop_front(0,1); cb_pop_front(1,1); cb_pop_front(2,1); cb_pop_front(5,1);
}
"""

WRITER = r"""
#include "dataflow_api.h"
void kernel_main() {
    uint32_t sx=get_arg_val<uint32_t>(0), sy=get_arg_val<uint32_t>(1), K=get_arg_val<uint32_t>(2), nb=get_arg_val<uint32_t>(3);
    for (uint32_t g=0; g<K; g++)
        for (uint32_t j=0; j<7; j++) {
            uint32_t cb=16+j; uint32_t base=get_arg_val<uint32_t>(4+j);
            cb_wait_front(cb,1);
            noc_async_write(get_read_ptr(cb), get_noc_addr(sx,sy,base + g*nb), nb);
            noc_async_write_barrier();
            cb_pop_front(cb,1);
        }
}
"""


def l1(dev, data=None, nt=1):
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*HOME), ttnn.CoreCoord(*HOME))])
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                           ttnn.ShardSpec(crs, [TS * nt, TS], ttnn.ShardOrientation.ROW_MAJOR))
    if data is None:
        return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, TS * nt, TS]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mc)
    return ttnn.from_torch(data.reshape(1, 1, TS * nt, TS).float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                           device=dev, memory_config=mc)


def affine_exponent_device(dev, gx, gy, a, b, c, K, nl=3):
    """D1: direction-B affine 3-limb int-matmul -> exponent [K,32,32] (host reconstructs -½|v|² for now;
    the fully-fused single kernel moves this on-chip as PHASE 0)."""
    A, B1, B2 = affine_operands(gx, gy, a, b, c)
    L1s, s1 = n_limb(B1, K, nl); L2s, s2 = n_limb(B2, K, nl)
    cfg = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 math_approx_mode=False, fp32_dest_acc_en=True)

    def T(t, H, Wd): return ttnn.from_torch(t.reshape(1, 1, H, Wd), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    tA = T(A, TS, TS)
    mm = lambda x, y: ttnn.to_torch(ttnn.matmul(x, y, compute_kernel_config=cfg, dtype=ttnn.float32)).reshape(TS, TS * K)
    E1 = [mm(tA, T(L1s[l], TS, TS * K)) for l in range(nl)]; E2 = [mm(tA, T(L2s[l], TS, TS * K)) for l in range(nl)]
    E = torch.empty(K, TS, TS, dtype=torch.double)
    for gk in range(K):
        sl = slice(gk * TS, (gk + 1) * TS)
        V1 = sum((128.0 ** l) * E1[l][:, sl].double() for l in range(nl)) * float(s1[gk])
        V2 = sum((128.0 ** l) * E2[l][:, sl].double() for l in range(nl)) * float(s2[gk])
        E[gk] = -0.5 * (V1 * V1 + V2 * V2)
    return E


def gaussians(gx, gy, a, b, c, K):
    g = torch.Generator().manual_seed(1)
    op = 0.4 + torch.rand(K, generator=g) * 0.4; col = 0.3 + torch.rand(K, generator=g) * 0.6
    return [dict(cx=float(gx[i]), cy=float(gy[i]), a=float(a[i]), b=float(b[i]), c=float(c[i]),
                 op=float(op[i]), col=float(col[i])) for i in range(K)]


def golden_backward(G):
    K = len(G)
    ii, jj = torch.meshgrid(torch.arange(TS), torch.arange(TS), indexing="ij")
    PX, PY = jj.double(), ii.double()
    dLdC = torch.rand(TS, TS, generator=torch.Generator().manual_seed(0)).double()
    gold = {k: [0.0] * K for k in ["col", "op", "a", "b", "c", "cx", "cy"]}
    S = torch.zeros(TS, TS).double(); Trun = torch.ones(TS, TS).double()
    for g in range(K):
        q = G[g]; dx, dy = PX - q["cx"], PY - q["cy"]
        gexp = torch.exp(-0.5 * (q["a"] * dx * dx + 2 * q["b"] * dx * dy + q["c"] * dy * dy)); alpha = q["op"] * gexp
        rec = 1 / (1 - alpha); Ti = Trun * rec; w = Ti * alpha
        dCda = Ti * q["col"] - S * rec; dLda = dLdC * dCda; base = dLda * alpha * (-0.5)
        gold["col"][g] = float((dLdC * w).sum()); gold["op"][g] = float((dLda * gexp).sum())
        gold["a"][g] = float((base * dx * dx).sum()); gold["b"][g] = float((base * 2 * dx * dy).sum())
        gold["c"][g] = float((base * dy * dy).sum())
        gold["cx"][g] = float((base * (-2) * (q["a"] * dx + q["b"] * dy)).sum())
        gold["cy"][g] = float((base * (-2) * (q["b"] * dx + q["c"] * dy)).sum())
        S = S + w * q["col"]; Trun = Ti
    return gold, dLdC


def run(dev, mode, K):
    gx, gy, a, b, c = scene(K)
    G = gaussians(gx, gy, a, b, c, K)
    gold, dLdC = golden_backward(G)
    exponent = (golden_exponent(gx, gy, a, b, c) if mode == "exact"
                else affine_exponent_device(dev, gx, gy, a, b, c, K))          # [K,32,32]

    ii, jj = torch.meshgrid(torch.arange(TS), torch.arange(TS), indexing="ij")
    px, py, dl = l1(dev, jj.double()), l1(dev, ii.double()), l1(dev, dLdC)
    tf, sz, ones = l1(dev, torch.ones(TS, TS)), l1(dev, torch.zeros(TS, TS)), l1(dev, torch.ones(TS, TS))
    ex = l1(dev, exponent.reshape(TS * K, TS), nt=K)                            # K exponent tiles, contiguous
    s_out, t_out = l1(dev), l1(dev)
    outs = [l1(dev, nt=K) for _ in range(7)]
    hp = dev.worker_core_from_logical_core(ttnn.CoreCoord(*HOME)); sx, sy = hp.x, hp.y
    NB = TS * TS * 4
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*HOME), ttnn.CoreCoord(*HOME))])

    def rt(arr):
        r = ttnn.RuntimeArgs(); r[HOME[0]][HOME[1]] = arr; return r
    cbf = lambda i, d: ttnn.CBDescriptor(total_size=d * NB, core_ranges=crs,
             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=NB)])
    ks = lambda s, arr, cfg, cta=[]: ttnn.KernelDescriptor(
        kernel_source=s, source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=crs, runtime_args=rt(arr), compile_time_args=cta, config=cfg)
    cargs = []
    for q in G:
        cargs += [f2u(q["cx"]), f2u(q["cy"]), f2u(q["a"]), f2u(2 * q["b"]), f2u(q["c"]), f2u(q["op"]), f2u(q["col"]), f2u(q["b"])]
    oaddr = [o.buffer_address() for o in outs]
    cbs = ([cbf(i, 2) for i in (0, 1, 2, 5, 6, 24, 25, 26, 27)] + [cbf(3, K)]
           + [cbf(i, 2) for i in (8, 9, 10, 11, 12, 13, 14)]
           + [cbf(i, 3) for i in (16, 17, 18, 19, 20, 21, 22)])
    prog = ttnn.ProgramDescriptor(kernels=[
        ks(READER, [sx, sy, px.buffer_address(), py.buffer_address(), dl.buffer_address(), tf.buffer_address(),
                    sz.buffer_address(), NB, K, ones.buffer_address(), s_out.buffer_address(), t_out.buffer_address(),
                    ex.buffer_address()], ttnn.ReaderConfigDescriptor()),
        ks(COMPUTE, cargs, ttnn.ComputeConfigDescriptor(), [K]),
        ks(WRITER, [sx, sy, K, NB] + oaddr, ttnn.WriterConfigDescriptor())],
        semaphores=[], cbs=cbs)
    ttnn.generic_op([px, outs[0]], prog)

    names = ["col", "op", "a", "c", "b", "cx", "cy"]
    scale = max(abs(gold[k][g]) for k in gold for g in range(K))
    worst, ww = 0.0, ""
    for i, n in enumerate(names):
        t = ttnn.to_torch(outs[i]).reshape(K, TS, TS)
        for g in range(K):
            e = abs(float(t[g, 0, 0]) - gold[n][g]) / scale
            if e > worst: worst, ww = e, f"{n}[{g}]"
    tag = "OK " if worst < 2e-2 else "FAIL"
    print(f"  [{tag}] mode={mode:6s} K={K}  worst_err/scale={worst:.2e} @{ww}  (gate 2e-2)")
    return worst < 2e-2


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "exact"
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    dev = ttnn.open_device(device_id=0)
    try:
        print(f"int-matmul fused backward — exponent from {mode}")
        modes = ["exact", "intmm"] if mode == "both" else [mode]
        ok = all(run(dev, m, K) for m in modes)
        print("FUSED_OK" if ok else "FUSED_FAIL")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
