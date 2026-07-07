"""Export a COLMAP scene to a flat .npz the bhtop bare-metal trainer can consume (no pycolmap in that venv).
Runs in the tt-metal venv (pycolmap). Downscales images (non-uniform resize -> per-axis fx/fy handle aspect),
scales intrinsics to match, subsamples views + point cloud, and inits Gaussians from the point cloud (mean=xyz,
color=rgb, scale=log(NN dist), quat=identity, opacity=0.5) — the same param convention as proj.h / het_x280.

  usage: prep_scene.py <scene_dir> <out.npz> [IMGW] [IMGH] [NVIEWS] [NGAUSS]
  e.g.:  python prep_scene.py work/nerf_data/garden /tmp/garden.npz 128 128 30 8000
"""
import sys, numpy as np
from pathlib import Path
from PIL import Image
import pycolmap

scene = Path(sys.argv[1]); out = sys.argv[2]
IMGW = int(sys.argv[3]) if len(sys.argv) > 3 else 128
IMGH = int(sys.argv[4]) if len(sys.argv) > 4 else 128
NVIEWS = int(sys.argv[5]) if len(sys.argv) > 5 else 30
NGAUSS = int(sys.argv[6]) if len(sys.argv) > 6 else 8000
assert IMGW % 16 == 0 and IMGH % 16 == 0, "IMGW/IMGH must be multiples of the 16px tile"

model = scene / "sparse" / "0"
if not model.exists(): model = scene / "sparse"
rec = pycolmap.Reconstruction(str(model))
imgdir = scene / "images"

# ---- cameras (world->cam Rv,tv + intrinsics), scaled to the downscaled resolution ----
poses, imgs, names = [], [], []
items = list(rec.images.items())
step = max(1, len(items) // NVIEWS)
for _id, img in items[::step][:NVIEWS]:
    cam = rec.cameras[img.camera_id]
    cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
    Rv = np.array(cfw.rotation.matrix(), dtype=np.float64)
    tv = np.array(cfw.translation, dtype=np.float64)
    W0, H0 = cam.width, cam.height
    sx, sy = IMGW / W0, IMGH / H0
    fx, fy = cam.focal_length_x * sx, cam.focal_length_y * sy
    cx, cy = cam.principal_point_x * sx, cam.principal_point_y * sy
    p = imgdir / img.name
    if not p.exists():
        cand = list(imgdir.glob(img.name.split('.')[0] + '.*'))
        if not cand: continue
        p = cand[0]
    im = Image.open(p).convert("RGB").resize((IMGW, IMGH), Image.BILINEAR)
    imgs.append(np.asarray(im, np.float32) / 255.0)                 # [H,W,3] in 0..1
    poses.append(np.concatenate([Rv.reshape(-1), tv, [fx, fy, cx, cy]]).astype(np.float32))  # 9+3+4=16
    names.append(img.name)
poses = np.stack(poses); imgs = np.stack(imgs)                      # [V,16], [V,H,W,3]

# ---- point cloud -> init Gaussians ----
xyz = np.array([p.xyz for p in rec.points3D.values()], np.float64)
rgb = np.array([p.color for p in rec.points3D.values()], np.float64) / 255.0
if len(xyz) > NGAUSS:
    sel = np.random.default_rng(0).choice(len(xyz), NGAUSS, replace=False); xyz, rgb = xyz[sel], rgb[sel]
N = len(xyz)
# init scale = log(dist to ~3rd nearest neighbor) (standard 3DGS); fall back to extent-based
try:
    from scipy.spatial import cKDTree
    d, _ = cKDTree(xyz).query(xyz, k=4); nn = np.clip(d[:, 1:].mean(1), 1e-4, None)
except Exception:
    ext = np.linalg.norm(xyz.max(0) - xyz.min(0)); nn = np.full(N, ext / N ** (1 / 3) * 0.5)
mean = xyz.astype(np.float32)
scale_log = np.log(nn).astype(np.float32)[:, None].repeat(3, 1)     # isotropic init
quat = np.tile(np.array([1, 0, 0, 0], np.float32), (N, 1))          # identity (wxyz)
op = np.full((N, 1), 0.5, np.float32)
col = rgb.astype(np.float32)
params = np.concatenate([mean, scale_log, quat, op, col], 1).astype(np.float32)  # [N,14]

np.savez(out, poses=poses, imgs=imgs, params=params, imgw=IMGW, imgh=IMGH, names=names)
print(f"[prep] {scene.name}: {len(poses)} views {IMGW}x{IMGH}, {N} Gaussians (from {len(rec.points3D)} pts) -> {out}")
print(f"[prep] scene extent={np.linalg.norm(xyz.max(0)-xyz.min(0)):.2f}  cam t range={poses[:,9:12].min():.1f}..{poses[:,9:12].max():.1f}")
