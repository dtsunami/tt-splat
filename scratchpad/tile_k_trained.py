import sys, numpy as np
from pathlib import Path
sys.path.insert(0,"ttgs/stages")
from train_gsplat import _load_cameras_bin,_load_images_bin,_qvec2rotmat,_camera_to_K
ply=Path("work/stump_test_v0/train/splat.ply"); raw=ply.read_bytes()
hdr=raw.index(b"end_header\n")+len(b"end_header\n")
N=32049; data=np.frombuffer(raw[hdr:hdr+N*62*4],dtype="<f4").reshape(N,62)
xyz=data[:,0:3].astype(np.float64); opacity=1/(1+np.exp(-data[:,54])); scale=np.exp(data[:,55:58]).max(1).astype(np.float64)
root=Path("work/nerf_data/stump/sparse/0"); cams=_load_cameras_bin(root/"cameras.bin"); imgs=_load_images_bin(root/"images.bin")
im=imgs[0]; cam=cams[im[3]]; K=_camera_to_K(cam); R=_qvec2rotmat(im[1]); t=im[2]
sc=1600/max(cam.width,cam.height); K=K*sc; K[2,2]=1; W,H=int(cam.width*sc),int(cam.height*sc)
Xc=(R@xyz.T+t[:,None]).T; z=Xc[:,2]; front=z>1e-3
uv=(K@Xc.T).T; uv=uv[:,:2]/np.clip(uv[:,2:3],1e-6,None)
rpix=3*K[0,0]*scale/np.clip(z,1e-3,None)
inb=front&(uv[:,0]>-rpix)&(uv[:,0]<W+rpix)&(uv[:,1]>-rpix)&(uv[:,1]<H+rpix)
uv,rpix,z,op=uv[inb],rpix[inb],z[inb],opacity[inb]
TS=32; NTX,NTY=(W+TS-1)//TS,(H+TS-1)//TS
tiles={}  # tile -> list of (z, opacity)
x0=np.clip(((uv[:,0]-rpix)//TS).astype(int),0,NTX-1);x1=np.clip(((uv[:,0]+rpix)//TS).astype(int),0,NTX-1)
y0=np.clip(((uv[:,1]-rpix)//TS).astype(int),0,NTY-1);y1=np.clip(((uv[:,1]+rpix)//TS).astype(int),0,NTY-1)
for i in range(len(uv)):
    for ty in range(y0[i],y1[i]+1):
        for tx in range(x0[i],x1[i]+1):
            tiles.setdefault(ty*NTX+tx,[]).append((z[i],op[i]))
Ks=np.array([len(v) for v in tiles.values()])
# real saturation depth S: sort by z, accumulate T*=(1-alpha_peak), stop at T<1e-4
Ss=[]
for v in tiles.values():
    T=1.0; s=0
    for zz,a in sorted(v):
        s+=1; T*=(1-min(a,0.99))
        if T<1e-4: break
    Ss.append(s)
Ss=np.array(Ss)
print(f"TRAINED stump (step-final, densify off, N={N}): in-frustum={inb.sum()} render={W}x{H} nonempty tiles={len(Ks)}")
print(f"K/tile: mean={Ks.mean():.0f} median={np.median(Ks):.0f} p90={np.percentile(Ks,90):.0f} max={Ks.max()}")
print(f"SATURATION depth S (real opacity, T<1e-4): mean={Ss.mean():.1f} median={np.median(Ss):.0f} p90={np.percentile(Ss,90):.0f}  -> early-term visits {Ss.sum()/Ks.sum()*100:.0f}% of K")
# serial-with-earlyterm cost = S ; eval cost = K (linear, matmul'd) ; triangular composite = K^2/40
serial_composite=Ss.sum(); eval_work=Ks.sum(); tri=(Ks*Ks/40)
print(f"COMPOSITE serial+earlyterm total-work ~ {serial_composite/1e3:.0f}k ; EVAL(linear) ~ {eval_work/1e3:.0f}k ; ratio eval/composite = {eval_work/serial_composite:.1f}x")
print(f"triangular-composite wins on {(tri<Ss).mean()*100:.1f}% tiles (vs serial+ET)")
