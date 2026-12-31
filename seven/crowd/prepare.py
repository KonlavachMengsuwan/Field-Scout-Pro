"""Assemble distinct plant panels, with a separate group for fresh labels."""
from pathlib import Path
import numpy as np
import json,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from detail.prepare import panels,stem,crop

def records(split,field):
    seen=set()
    def check(p):
        key=p['file'],p['id']
        assert key not in seen and len(p['leaves'])<16,key
        seen.add(key)
    for name in ([split,'hold'] if split=='test' else [split]):
        for p,raw,plant,blade,extra in panels(name,field):
            check(p)
            yield p,raw,plant,blade,extra,'challenge' if name=='hold' else 'main'
    stem.HERE=HERE
    for p,raw,plant,blade in stem.marks(split,field):
        check(p)
        yield p,raw,plant,blade,True,'fresh'

def prepare(split,field,root):
    assert split in ('train','val','test')
    root.mkdir(exist_ok=True,parents=True)
    data=[]
    n=pairs=0
    if split=='train':
        keys=json.loads((field/'keys.json').read_text('utf8'))[split]
        ids=np.memmap(root/'proposals.u16',mode='r',dtype='<u2',shape=(len(keys),600,600))
    for p,raw,plant,blade,extra,panel in records(split,field):
        n+=len(p['leaves'])
        if split=='train':
            exact=crop(raw,plant,blade)
            pred=ids[keys.index(p['file'])]
            hits=np.bincount(pred[plant],minlength=2)
            j=1+hits[1:].argmax()
            observed=pred==j
            perturbed=exact
            if hits[j]>.36*plant.sum() and hits[j]>.4*observed.sum():
                # Keep the annotation mask around the noisy support for
                # foreground loss. Exterior contaminants are known negatives.
                perturbed=crop(raw,observed,blade)
                a,b=np.where(observed)
                yy,xx=np.mgrid[:128,:128].astype(np.float32)
                span=max(np.ptp(a),np.ptp(b))+1
                tx=(xx-63.5)*(span/104.)+.5*(b.max()+b.min())
                ty=(yy-63.5)*(span/104.)+.5*(a.max()+a.min())
                trueMask=plant[np.clip(np.floor(ty+.5).astype(int),0,599),np.clip(np.floor(tx+.5).astype(int),0,599)]
                known=perturbed[...,3]*trueMask
                pairs+=1
            else:known=exact[...,3]
            data.append(np.stack([np.dstack((exact,exact[...,3])),np.dstack((perturbed,known))]))
        else:
            y,x=np.where(plant)
            tol=max(3.,.1*(max(np.ptp(x),np.ptp(y))+1))
            blades=[]
            for j,l in enumerate(p['leaves']):
                idx=np.flatnonzero(blade.ravel()==j+1).tolist()
                if extra:assert isinstance(l.get('overlap'),bool)
                assert idx
                blades.append(dict(area=len(idx),overlap=l.get('overlap'),pixels=idx,base=l['base']))
            data.append(dict(file=p['file'],id=p['id'],cls=p['class'],tol=tol,hub=p['hub'],panel=panel,
                extra=extra,complete=p.get('complete',False),leaves=blades))
    if split=='train':np.save(root/'crops.npy',np.stack(data))
    else:(root/(split+'-panel.json')).write_text(json.dumps(data,separators=(',',':'))+'\n',encoding='utf8')
    print(split,len(data),'plants',n,'leaves',pairs,'alternate crops',flush=True)
if __name__=='__main__':prepare(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
