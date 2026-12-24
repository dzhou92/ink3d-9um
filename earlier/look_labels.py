import numpy as np, pyarrow.parquet as pq, collections
from ink3d.volume import DATA
t = pq.read_table(DATA/"stos_ink_labels.parquet")
s=t["scroll"].to_numpy(zero_copy_only=False); l=t["label"].to_numpy(zero_copy_only=False); g=t["grown"].to_numpy(zero_copy_only=False)
off=t["points_zyx"].combine_chunks(); o=off.offsets.to_numpy(); v=off.values.flatten().to_numpy(zero_copy_only=False).reshape(-1,3) if hasattr(off.values,'flatten') else None
n=np.diff(o)
for k in sorted(set(zip(s,l,g))):
    m=(s==k[0])&(l==k[1])&(g==k[2]); idx=np.flatnonzero(m)
    lo=np.min([v[o[i]:o[i+1]].min(0) for i in idx],0); hi=np.max([v[o[i]:o[i+1]].max(0) for i in idx],0)
    print(k,len(idx),int(n[m].sum()),lo.astype(int),hi.astype(int))
