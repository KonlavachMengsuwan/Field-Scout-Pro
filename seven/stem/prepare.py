"""Verify the supplement, rasterize visible leaf sketches and make stem targets."""
import json,sys
from pathlib import Path
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent

def marks(split,field):
    keys=json.loads((field/'keys.json').read_text())[split]
    data=np.load(field/(split+'.npy'),mmap_mode='r')
    records=json.loads((HERE/(split+'.json')).read_text(encoding='utf-8-sig'))['plants']
    assert len(set((p['file'],p['id']) for p in records))==len(records)
    for p in records:
        raw=data[keys.index(p['file'])]
        parent=raw[...,4]==p['id']
        assert 0<p['id']<255 and np.all(raw[...,3][parent]==p['class']) and parent.any()
        assert p['quality'] in ('clear','inferred')
        def check(xy):
            x,y=xy
            assert 0<=x<600 and 0<=y<600 and parent[y,x],(p['file'],p['id'],xy)
        check(p['hub'])
        blade=np.zeros((600,600),np.uint8)
        for i,l in enumerate(p['leaves'],1):
            poly=np.int32(l['polygon'])
            assert poly.min()>=0 and poly.max()<600 and len(poly)>=3
            outline=cv2.fillPoly(np.zeros_like(blade),[poly],1)>0
            for key in ['point','base']:
                pt=l[key]
                check(pt)
                assert outline[pt[1],pt[0]],(p['file'],p['id'],key,pt)
            assert l['point']!=l['base']
            # Keep the first visible blade at ambiguous boundaries.
            blade[(blade==0)&parent&outline]=i
        for i,l in enumerate(p['leaves'],1):
            for key in ['base','point']:
                x,y=l[key]
                if split=='train':blade[y,x]=i
                assert blade[y,x]==i
        yield p,raw,parent,blade

def build(split,field,output):
    output.mkdir(exist_ok=True,parents=True)
    records=[]
    n=0
    for p,raw,parent,blade in marks(split,field):
        hx,hy=p['hub']
        n+=len(p['leaves'])
        if split!='train':
            records.append(dict(file=p['file'],id=p['id'],area=int(parent.sum()),
              masks=[np.flatnonzero(blade.ravel()==k+1).tolist() for k in range(len(p['leaves']))]))
            continue
        # A local 288 px window, reflected only for RGB. Supervise real pixels.
        a=np.arange(288)-144
        ix=np.clip(a+hx,0,599);iy=np.clip(a+hy,0,599)
        idx=np.ix_(iy,ix)
        rgb=cv2.copyMakeBorder(raw[...,:3],144,144,144,144,cv2.BORDER_REFLECT)[hy:hy+288,hx:hx+288]
        y,x=np.meshgrid(a,a,indexing='ij')
        inside=(0<=x+hx)&(x+hx<600)&(0<=y+hy)&(y+hy<600)
        m=parent[idx]&inside
        b=blade[idx]*inside
        valid=(raw[...,4][idx]==0)|m
        sigma=np.clip(np.sqrt(parent.sum())*.115,1.8,7.)
        heat=np.exp(-.5*(x*x+y*y)/(sigma*sigma))*inside
        bases=np.array([[hx,hy]]+[l['base'] for l in p['leaves']])[b]
        near=(valid|(heat>.1))&inside
        # Channels RGB, parent, annotated blade, base dx/dy, hub dx/dy,
        # whorl heat, heat-valid region, reliability, scale, class supervision.
        t=np.stack([*rgb.transpose(2,0,1),m,b>0,bases[...,0]-hx-x,bases[...,1]-hy-y,
            -x,-y,heat,near,np.full_like(heat,1 if p['quality']=='clear' else .6),
            np.full_like(heat,1/np.clip(np.sqrt(parent.sum()),12.,95.)),valid&inside],-1).astype(np.float16)
        records.append(t)
    print(split,'plants',len(records),'leaves',n,flush=True)
    if split=='train':
        np.save(output/'stem.npy',np.stack(records))
    else:
        (output/(split+'-masks.json')).write_text(json.dumps(records,separators=(',',':')),encoding='utf8')
if __name__=='__main__':build(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
