"""Native-resolution training windows. No window is drawn from a final test session."""
from sources import *
from concurrent.futures import ThreadPoolExecutor
root=R/'tiny'
def prepare(pair):
    (r,s),targets=pair
    path=r['file'];name=path.stem;sp=r['split']
    assert sha(path.read_bytes())==r['sha256']
    assert sha(r['mask'].read_bytes())==r['mask_sha256']
    sem=cv2.imread(str(r['mask']),-1)
    image=cv2.imread(str(path))
    h,w=sem.shape
    assert (h,w)==image.shape[:2]
    rng=random.Random('tiny'+name)
    boxes=[]
    for p in crops(s):boxes.append((p['x'],p['y'],p['a'],p['b'],p['kind'],0))
    boxes.extend([(*p,1)for p in plants(s)])
    result=[]
    for i,tar in enumerate(targets):
        d=min(w,h,rng.randint(428,712) if sp=='train'else 592)
        if tar:
            X,Y,A,B,_=tar
            l=max(0,min(w-d,int(X+A*.5-d*rng.uniform(.15,.85))))
            t=max(0,min(h-d,int(Y+B*.5-d*rng.uniform(.15,.85))))
        else:l,t=rng.randint(0,w-d),rng.randint(0,h-d)
        dst=name+'_'+str(i)
        labels=[];count=collections.Counter()
        for x,y,a,b,k,c in boxes:
            x0,y0=max(x,l),max(y,t);x1,y1=min(x+a,l+d),min(y+b,t+d)
            if min(x1-x0,y1-y0)<4:continue
            mask=(sem[y0:y1,x0:x1]==k).astype('uint8')
            poly=encode(mask,x0-l,y0-t,d,d)
            if poly:
                labels.append(str(c)+' '+poly)
                count['crop'if c==0 else 'weed']+=1
                if c and max(a,b)<30:count['tiny']+=1
        assert cv2.imwrite(str(root/'images'/sp/(dst+'.jpg')),image[t:t+d,l:l+d],[cv2.IMWRITE_JPEG_QUALITY,97])
        (root/'labels'/sp/(dst+'.txt')).write_text(''.join(f+'\n'for f in labels))
        result.append(count)
    return sp,result
def main():
    for sp in ('train','val'):
        for d in ('images','labels'):(root/d/sp).mkdir(parents=True,exist_ok=True)
    jobs=[];control=[];rng=random.Random(919)
    source=collections.defaultdict(collections.Counter)
    for r,s in gather():
        sp=r['split'];tiny=[p for p in plants(s)if max(p[2:4])<30]
        if not tiny:
            if sp=='train':control.append(((r,s),[None]))
            else:jobs.append(((r,s),[None]))
            continue
        rng.shuffle(tiny)
        chosen=[tiny[0]]
        for x in tiny[1:]:
            if len(chosen)>=(2 if sp=='val' else 3):break
            if min(math.dist(x[:2],y[:2]) for y in chosen)>390:chosen.append(x)
        jobs.append(((r,s),chosen))
        source[sp].update(tiny=len(tiny),positive_frames=1)
    jobs+=rng.sample(control,275)
    with ThreadPoolExecutor(max_workers=6)as pool:
        for i,(sp,counts)in enumerate(pool.map(prepare,jobs)):
            source[sp].update(frames=1,windows=len(counts))
            for c in counts:source[sp].update({k+'_instances':v for k,v in c.items()})
            if i%250==0:print(i,flush=True)
    (root/'data.yaml').write_text(f'path: "{root.as_posix()}"\ntrain: images/train\nval: images/val\nnames:\n  0: crop\n  1: weed\n')
    (R/'tiny-summary.json').write_text(json.dumps(source,indent=2))
    print(source,flush=True)
if __name__=='__main__':main()
