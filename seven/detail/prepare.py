"""Assemble the open leaf panels. Run separately for train, val and test."""
from pathlib import Path
import cv2, json, sys
import numpy as np
from importlib.util import spec_from_file_location, module_from_spec
HERE=Path(__file__).resolve().parent
spec=spec_from_file_location('stem_prep',HERE.parent/'stem'/'prepare.py')
stem=module_from_spec(spec)
spec.loader.exec_module(stem)

def panels(split,field):
    # Reuse the published membership and rasterization rules on both panels.
    seen=set()
    folders=[HERE.parent/'stem',HERE]
    if split=='hold':
        split='test'
        for folder in folders:
            data=json.loads((folder/'test.json').read_text('utf-8-sig'))
            seen.update((r['file'],r['id']) for r in data['plants'])
        folders=[HERE/'challenge']
    for folder in folders:
        stem.HERE=folder
        for p,raw,plant,blade in stem.marks(split,field):
            key=(p['file'],p['id'])
            assert key not in seen and len(p['leaves'])<16,key
            seen.add(key)
            if not p['leaves']:continue
            yield p,raw,plant,blade,folder!=HERE.parent/'stem'

def crop(raw,plant,blade):
    y,x=np.where(plant)
    span=max(np.ptp(x),np.ptp(y))+1
    yy,xx=np.mgrid[:128,:128].astype(np.float32)
    tx=(xx-63.5)*(span/104.)+.5*(x.min()+x.max())
    ty=(yy-63.5)*(span/104.)+.5*(y.min()+y.max())
    rgb=cv2.remap(raw[...,:3],tx.astype('f'),ty.astype('f'),cv2.INTER_LINEAR)
    a=np.clip(np.floor(ty+.5).astype(int),0,599)
    b=np.clip(np.floor(tx+.5).astype(int),0,599)
    valid=plant[a,b]&(tx>=-.5)&(ty>=-.5)&(tx<599.5)&(ty<599.5)
    return np.dstack((rgb,valid,blade[a,b]*valid)).astype(np.uint8)

def build(split,field,root):
    assert split in ('train','val','test','hold')
    root.mkdir(exist_ok=True,parents=True)
    records=[]
    n=0
    for p,raw,plant,blade,extra in panels(split,field):
        n+=len(p['leaves'])
        if split=='train':
            records.append(crop(raw,plant,blade))
        else:
            y,x=np.where(plant)
            tol=max(3.,.1*(max(np.ptp(x),np.ptp(y))+1))
            blades=[]
            for j,l in enumerate(p['leaves']):
                idx=np.flatnonzero(blade.ravel()==j+1).tolist()
                assert l.get('overlap') in (True,False) if extra else True
                assert len(idx)>0
                blades.append(dict(area=len(idx),overlap=l.get('overlap'),pixels=idx,base=l['base']))
            records.append(dict(file=p['file'],id=p['id'],cls=p['class'],tol=tol,hub=p['hub'],
                extra=extra,complete=p.get('complete',False),leaves=blades))
    if split=='train':np.save(root/'crops.npy',np.stack(records))
    else:(root/(split+'-panel.json')).write_text(json.dumps(records,separators=(',',':'))+'\n',encoding='utf8')
    print(split,len(records),'plants',n,'leaves')

if __name__=='__main__':build(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
