"""Paired image bootstrap restricted to points covered by both methods."""
from pathlib import Path
import json
import sys
import numpy as np

def analyze(path):
    rows=sorted(json.loads(path.read_text(encoding='utf8'))['records'],key=lambda x:x['file'])
    assert len(rows)==len(set(r['file'] for r in rows))==18
    table=np.array([[r[k] for k in ('correctBefore','correctAfter','both')] for r in rows])
    old,new,n=table.sum(axis=0)
    rng=np.random.default_rng(8881)
    draws=rng.integers(18,size=(10000,18))
    a,b,den=table[draws].sum(axis=1).T
    good=den>0
    delta=(b[good]-a[good])/den[good]
    lo,hi=np.percentile(delta,[2.5,97.5])
    return dict(photos=18,points=int(n),seed=8881,replicates=int(good.sum()),before=old/n,
                after=new/n,difference=(new-old)/n,low=lo,high=hi)

if __name__=='__main__':
    out=analyze(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(out,indent=2)+'\n',encoding='utf8',newline='\n')
