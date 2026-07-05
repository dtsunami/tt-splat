import sys, numpy as np
from pathlib import Path
sys.path.insert(0, "ttgs/stages")
from train_gsplat import _load_points3d_bin, _load_cameras_bin, _load_images_bin, _qvec2rotmat, _camera_to_K, _COLMAP_CAMERA_MODELS
scene = sys.argv[1] if len(sys.argv)>1 else "stump"
root = Path(f"work/nerf_data/{scene}/sparse/0")
xyz,_ = _load_points3d_bin(root/"points3D.bin")
cams = _load_cameras_bin(root/"cameras.bin"); imgs = _load_images_bin(root/"images.bin")
# pick first image; build K,R,t; render at long-edge=1600 (training res)
im = imgs[0]; cam = cams[im[3]]; K = _camera_to_K(cam); R=_qvec2rotmat(im[1]); t=im[2]
W0,H0 = cam.width, cam.height; scale = 1600.0/max(W0,H0)
K=K*scale; K[2,2]=1.0; W,H = int(round(W0*scale)), int(round(H0*scale))
# 3DGS kNN scale init: world sigma = mean dist to 3 nearest neighbors
from scipy.spatial import cKDTree
d,_ = cKDTree(xyz).query(xyz, k=4); sig = d[:,1:].mean(1)             # [N] world-space 1-sigma
Xc = (R@xyz.T + t[:,None]).T                                          # camera space
z = Xc[:,2]; front = z>1e-3
uv = (K@Xc.T).T; uv = uv[:,:2]/np.clip(uv[:,2:3],1e-6,None)
rpix = 3.0 * (K[0,0]*sig/np.clip(z,1e-3,None))                        # 3-sigma pixel radius
inb = front & (uv[:,0]>-rpix)&(uv[:,0]<W+rpix)&(uv[:,1]>-rpix)&(uv[:,1]<H+rpix)
uv,rpix,z = uv[inb],rpix[inb],z[inb]
TS=32; NTX,NTY=(W+TS-1)//TS,(H+TS-1)//TS; ntiles=NTX*NTY
K_per=np.zeros(ntiles,dtype=np.int64)
x0=np.clip(((uv[:,0]-rpix)//TS).astype(int),0,NTX-1); x1=np.clip(((uv[:,0]+rpix)//TS).astype(int),0,NTX-1)
y0=np.clip(((uv[:,1]-rpix)//TS).astype(int),0,NTY-1); y1=np.clip(((uv[:,1]+rpix)//TS).astype(int),0,NTY-1)
for i in range(len(uv)):
    for ty in range(y0[i],y1[i]+1):
        base=ty*NTX
        K_per[base+x0[i]:base+x1[i]+1]+=1
nz=K_per[K_per>0]
print(f"scene={scene}  N_pts={len(xyz)}  in-frustum(3s AABB)={inb.sum()}  render={W}x{H}  tiles={ntiles} ({NTX}x{NTY}) nonempty={len(nz)}")
print(f"K/tile: mean={nz.mean():.1f} median={np.median(nz):.0f} p90={np.percentile(nz,90):.0f} p99={np.percentile(nz,99):.0f} max={nz.max()}")
for thr in (16,32,48,64):
    ft=(nz<=thr).mean()*100
    print(f"  tiles K<= {thr:3d}: {ft:5.1f}%")
# WORK concentration (serial ~ sum K over tiles; do heavy tiles dominate?)
sk=np.sort(nz)[::-1]; cum=np.cumsum(sk)/nz.sum()
print(f"work(serial ~ Sum K): top 5% tiles hold {cum[int(0.05*len(sk))]*100:4.1f}% ;  top 20% hold {cum[int(0.20*len(sk))]*100:4.1f}%")
# HYBRID break-even: serial cost=K (no ET) or min(K,S); triangular=K^2/SP (FPU/SFPU throughput ratio)
for SP,S in [(40,1e9),(40,20),(20,20)]:
    tri=nz*nz/SP; ser=np.minimum(nz,S)
    use_tri=tri<ser
    frame_serial=ser.sum(); frame_hybrid=np.where(use_tri,tri,ser).sum()
    print(f"  [FPU/SFPU={SP}x, earlyterm_sat={S if S<1e8 else 'off'}] triangular-wins on {use_tri.mean()*100:4.1f}% tiles;"
          f" frame speedup vs all-serial = {frame_serial/frame_hybrid:.2f}x")
