import numpy as np
from ink3d.scrolls import *
for p in PAIRS.values():
    try:
        m=published_transform(p.scroll,p.fine,p.coarse); print(p.scroll,np.round(m,4).tolist(),"scale",np.round(np.linalg.norm(m[:,:3],axis=0),4), "mirrored" if np.linalg.det(m[:,:3])<0 else "")
    except KeyError as e: print(e)
