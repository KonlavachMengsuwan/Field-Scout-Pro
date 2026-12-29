from pathlib import Path
import sys,os,math,csv,hashlib,json,random,collections,shutil
R=Path(__file__).resolve().parent
W=R.parent
sys.path.insert(0,str(W/'multi'))
from get_more import all_sets,crops,overlapping,read,sha,common
from stage_dense import split_mask
from stage_crops import WEEDS,encode
import numpy as np,cv2
cv2.setNumThreads(1)
def plants(s):
    w,h=s['metadata']['width'],s['metadata']['height']
    data=[]
    for d in s.get('ground_truth',{}).get('detections',[]):
        k=d['label_id']
        if k not in WEEDS:continue
        x,y,a,b=[round(t*v)for t,v in zip(d['bounding_box'],(w,h,w,h))]
        data.append((x,y,a,b,k))
    return data
def gather():
    prev,seen,src=all_sets()
    hashes={Path(r['name']).stem:r['sha256']for r in read(W/'cropcount/masks.csv')}
    prev.extend([{**r,'file':W/'multi/frames'/r['name']}for r in read(W/'multi/more.csv')])
    for r in prev:
        if r['split']=='test' or r['file'].parents[1]==W/'overlap/supplement':continue
        f=r['name'];stem=Path(f).stem
        if 'mask_sha256'not in r:r.update(maskdir=W/'cropcount/masks',mask_sha256=hashes[stem])
        else:r.update(maskdir=r['file'].parents[1]/'masks')
        r['mask']=r['maskdir']/(stem+'.png')
        assert seen[r['session']]=={r['split']}
        yield r,src[f]
if __name__=='__main__':
    a=collections.defaultdict(collections.Counter)
    for r,s in gather():
        k=r['split']
        p=plants(s)
        z=[v for v in p if max(v[2],v[3])<30]
        a[k].update(dict(images=1,total=len(p),wf=bool(z),tiny=len(z),minis=sum(max(v[2],v[3])<15 for v in z)))
        if any(c['id']==4 for c in crops(s)):
            c=[c for c in crops(s)if c['id']==4];n=overlapping(c)
            a[k].update(dict(pf=1,p=len(c),ov=len(n)))
            if k=='val':print(r['name'],[(v['a'],v['b']) for v in c])
    print(a)
