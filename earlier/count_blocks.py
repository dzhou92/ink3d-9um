import sys, numpy as np
from ink3d.scrolls import *
from ink3d.labels import load_rows, voxel_labels
for s in sys.argv[1:]:
    r=load_rows(s); pts,ink=voxel_labels(r)
    q=apply(published_transform(s,PAIRS[s].fine,PAIRS[s].coarse),pts) if s in PAIRS else (pts-1.5)/4
    q=np.round(q).astype(int); b=np.unique(q//64,axis=0); c=np.unique(q//128,axis=0); v=np.unique(q,axis=0)
    # chunks needed for 128^3 crops centred on any label
    need=set()
    for o in b: 
        for z in range((o[0]*64-64)//128,(o[0]*64+127)//128+1):
            for y in range((o[1]*64-64)//128,(o[1]*64+127)//128+1):
                for x in range((o[2]*64-64)//128,(o[2]*64+127)//128+1): need.add((z,y,x))
    print(s,"blocks64",len(b),"chunks128",len(c),"crop chunks",len(need),"GB",round(len(need)*2.097/1000,2),"label voxels",len(v),"z",q[:,0].min(),q[:,0].max(),flush=True)
    print("   ink by z decile",[(int(a),int(((q[:,0]>=a)&(q[:,0]<e)&ink).sum()),int(((q[:,0]>=a)&(q[:,0]<e)&~ink).sum())) for a,e in zip(*(lambda h:(h[:-1],h[1:]))(np.linspace(q[:,0].min(),q[:,0].max()+1,9).astype(int)))],flush=True)
