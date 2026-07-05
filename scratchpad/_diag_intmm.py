import torch, ttnn, numpy as np
dev=ttnn.open_device(device_id=0)
print("dtypes:", [d for d in dir(ttnn) if any(k in d.lower() for k in ('int','uint'))][:20])
# try an int8 (or int32) matmul: [64,32]@[32,64] with known integer values, check exactness
A=torch.randint(-8,8,(64,32)); B=torch.randint(-8,8,(32,64)); ref=(A.float()@B.float())
for name,dt in [("int8",getattr(ttnn,'int8',None)),("uint8",getattr(ttnn,'uint8',None)),
                ("int32",getattr(ttnn,'int32',None)),("bfloat8_b",getattr(ttnn,'bfloat8_b',None))]:
    if dt is None: print(f"  {name}: not present"); continue
    try:
        ta=ttnn.from_torch(A.reshape(1,1,64,32),dtype=dt,layout=ttnn.TILE_LAYOUT,device=dev)
        tb=ttnn.from_torch(B.reshape(1,1,32,64),dtype=dt,layout=ttnn.TILE_LAYOUT,device=dev)
        tc=ttnn.matmul(ta,tb)
        out=ttnn.to_torch(tc).reshape(64,64).float()
        print(f"  {name}: matmul OK  max|err|={ (out-ref).abs().max().item():.3e}  out.dtype={tc.dtype}")
    except Exception as e:
        print(f"  {name}: FAILED {type(e).__name__}: {str(e)[:80]}")
ttnn.close_device(dev)
