#!/bin/bash
set -e

# Setup directories
mkdir -p tests/integration
mkdir -p tests/validation
mkdir -p scripts/diagnostics
mkdir -p scripts/benchmarks
mkdir -p scripts/tools
mkdir -p src/prototypes
mkdir -p outputs/logs

# Move integration & smoke tests
for f in test_adam.py test_color.py test_color_fused.py test_color_trace.py test_conv64.py \
         test_grid.py test_intmm_live.py test_nonsquare.py test_proj.py test_proj_bwd.py \
         test_raster_chanpar.py test_scale.py test_scale_conv.py test_webapp_telemetry.py \
         test_device_converge.py test_device_grad.py test_device_grad64.py test_resident.py \
         test_resident_train_tt.py test_fb_maxnb.py test_render_device.py \
         test_R3_integration.py test_S4_argpack.py test_s5_binsort.py \
         smoke_recip.py smoke_reduce.py; do
    if [ -f "scratchpad/$f" ]; then git mv "scratchpad/$f" "tests/integration/"; fi
done

# Move validation
for f in validate_bubblegun.py validate_densify.py validate_densify_e2e.py validate_loss_e2e.py \
         validate_pose_e2e.py validate_pose_gradcheck.py validate_session.py; do
    if [ -f "scratchpad/$f" ]; then git mv "scratchpad/$f" "tests/validation/"; fi
done

# Move diagnostics
for f in probe_E1_readback.py probe_E2_reduce_precision.py probe_E3_owner_reduce.py \
         probe_E4_inbox_sizing.py probe_E5_l1_param_stream.py \
         probe_S0_depthbucket.py probe_S1_tile_assign.py probe_S2_dev_countsort.py \
         probe_S2_dev_inc2.py probe_S2_tile_reduce.py probe_matmul_reduce.py \
         _diag_intmm.py; do
    if [ -f "scratchpad/$f" ]; then git mv "scratchpad/$f" "scripts/diagnostics/"; fi
done

# Move benchmarks
for f in bench_S2.py perf_resident.py prof_projection.py profile_resident.py \
         ramp_virus.py ramp_virus2.py; do
    if [ -f "scratchpad/$f" ]; then git mv "scratchpad/$f" "scripts/benchmarks/"; fi
done

# Move bench_ab.sh from root
if [ -f "bench_ab.sh" ]; then git mv bench_ab.sh "scripts/benchmarks/"; fi

# Move tools
for f in model_tile_complexity.py prep_scene.py tile_k_dist.py tile_k_trained.py; do
    if [ -f "scratchpad/$f" ]; then git mv "scratchpad/$f" "scripts/tools/"; fi
done

# Move prototypes
for f in proto_R1_tileblock_fwd.py proto_R2_tileblock_bwd.py proto_tilevm.py \
         proto_bwd_kernel.py proto_bwd_kloop.py proto_bwd_kloop2.py proto_fp32_spike.py \
         proto_proj_bwd.py proto_recon_bwd.py proto_intmm_backward.py \
         proto_intmm_backward_fused.py proto_intmm_backward_grid.py \
         proto_intmm_exp_affine.py proto_intmm_raster.py proto_S2_countsort.py \
         proto_S2_inkernel_reduce.py proto_matmul_raster.py proto_refuse.py \
         proto_sfpu_matmul_coexist.py; do
    if [ -f "scratchpad/$f" ]; then git mv "scratchpad/$f" "src/prototypes/"; fi
done

# Move logs (untrack them)
for f in pose_e2e.log pose_gradcheck.log; do
    if [ -f "scratchpad/$f" ]; then 
        git rm --cached "scratchpad/$f" || true
        mv "scratchpad/$f" "outputs/logs/"
    fi
done

# Add .gitignore for logs if not existing
echo "*" > outputs/logs/.gitignore
git add -f outputs/logs/.gitignore

# Clean scratchpad
rm -rf scratchpad/__pycache__
rmdir scratchpad || echo "scratchpad not empty"

# Commit changes
git add .
git commit -m "chore: consolidate scratchpad into tests, scripts, and prototypes"

echo "Consolidation complete!"
