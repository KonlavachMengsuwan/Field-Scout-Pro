"""Harvest detector C errors on the training partition only. No pseudo-labels."""
import os,sys,hashlib,time,json,math,random,collections,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parent
os.chdir(P)
from fit import W
sys.path.insert(0,str(W/'detail'))
from sources import gather,crops,plants,sha,encode,cv2,np
H=P/'hard'
DS=H/'dataset'
def load(pair):
    r,s=pair
    assert r['split']=='train' and sha(r['file'].read_bytes())==r['sha256'] and sha(r['mask'].read_bytes())==r['mask_sha256']
    rgb=cv2.imread(str(r['file']))
    mask=np.squeeze(cv2.imread(str(r['mask']),-1))
    h,w=mask.shape
    assert (h,w)==rgb.shape[:2]==(1088,1920)
    def grid(n):
        k=math.ceil((n-608)/512)
        return [round(i*(n-608)/k) for i in range(k+1)]
    origins=[(x,y) for y in grid(h) for x in grid(w)]
    batch=np.stack([cv2.resize(rgb[y:y+608,x:x+608],(672,672))[:,:,::-1] for x,y in origins])
    all_boxes=[]
    for d in s.get('ground_truth',{}).get('detections',[]):
        x,y,a,b=[round(t*v)for t,v in zip(d['bounding_box'],(w,h,w,h))]
        all_boxes.append((x,y,x+a,y+b))
    return r['name'],mask,all_boxes,crops(s),origins,batch
def common(u,v):
    return max(0,min(u[2],v[2])-max(u[0],v[0]))*max(0,min(u[3],v[3])-max(u[1],v[1]))
def area(b):
    return (b[2]-b[0])*(b[3]-b[1])
def filter_predictions(frame,pred):
    name,sem,boxes,targets,origins,_=frame
    accepted=[]
    for j,cx,cy,a,b,crop,weed in sorted(pred.tolist(),key=lambda z:-z[-1]):
        l,t=origins[int(j)]
        x,y,r,d=[round(z*608/672) for z in (cx-a/2,cy-b/2,cx+a/2,cy+b/2)]
        if min(x,y,608-r,608-d)<3 or min(r-x,d-y)<4 or max(r-x,d-y)>46:continue
        box=[l+x,t+y,l+r,t+d]
        if any(common(box,q['box'])>.25*min(area(box),area(q['box']))for q in accepted):continue
        u,v,m,n=box
        patch=sem[v:n,u:m]
        kind=None
        if not np.any(patch) and not any(common(box,q)>0 for q in boxes):
            kind='background'
        else:
            for c in targets:
                cbox=[c['x'],c['y'],c['x']+c['a'],c['y']+c['b']]
                shared=common(box,cbox)
                if shared<.45*area(box) or np.count_nonzero(patch==c['kind'])<area(box)*.22:continue
                if np.any((patch!=0)&(patch!=c['kind'])):continue
                if any(common(box,q)>0 and tuple(cbox)!=q for q in boxes):continue
                kind='crop';break
        if kind:
            accepted.append(dict(name=name,box=box,score=round(weed,7),kind=kind))
    return accepted
def mine(rows,weights):
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(1)
    model=YOLO(str(weights)).model.eval().fuse().to('cuda').half()
    found=[]
    start=time.time()
    with ThreadPoolExecutor(max_workers=4) as pool,torch.inference_mode():
        pending=collections.deque()
        it=iter(rows)
        for pair in rows[:8]:pending.append(pool.submit(load,next(it)))
        done=0
        while pending:
            frames=[]
            for _ in range(min(2,len(pending))):
                frames.append(pending.popleft().result())
                pair=next(it,None)
                if pair:pending.append(pool.submit(load,pair))
            inp=torch.from_numpy(np.concatenate([f[5]for f in frames])).to('cuda').permute(0,3,1,2).half().div_(255)
            pred=model(inp)[0][:,:6,:].transpose(1,2)
            idx,anchor=torch.where((pred[:,:,5]>=.055)&(pred[:,:,5]>pred[:,:,4])&(pred[:,:,2]<54)&(pred[:,:,3]<54))
            arr=torch.cat((idx[:,None].float(),pred[idx,anchor].float()),dim=1).cpu().numpy()
            for j,f in enumerate(frames):
                a=arr[(arr[:,0]//8)==j].copy()
                a[:,0]-=j*8
                found.extend(filter_predictions(f,a))
            done+=len(frames)
            if done%100==0 or done==len(rows):print('Train frames',done,'s',round(time.time()-start),collections.Counter(q['kind']for q in found),flush=True)
    return found
def choose(found):
    selected=[]
    for kind,cap in [('background',420),('crop',140)]:
        by_frame=collections.Counter();by_session=collections.Counter()
        for row in sorted([q for q in found if q['kind']==kind],key=lambda q:-q['score']):
            name=row['name']
            if by_frame[name]>=1 or by_session[name[:8]]>=12:continue
            if row['score']<.08:break
            selected.append(row);by_frame[name]+=1;by_session[name[:8]]+=1
            if sum(by_frame.values())>=cap:break
    return selected
def stage(job):
    i,r,s,q=job
    rng=random.Random('hard11-'+str(i))
    image=cv2.imread(str(r['file']));sem=np.squeeze(cv2.imread(str(r['mask']),-1))
    h,w=sem.shape
    X,Y,A,B=q['box']
    d=rng.randint(474,650)
    left=max(0,min(w-d,round((X+A)/2-d*rng.uniform(.25,.75))))
    top=max(0,min(h-d,round((Y+B)/2-d*rng.uniform(.25,.75))))
    candidates=[(p['x'],p['y'],p['a'],p['b'],p['kind'],0)for p in crops(s)]
    candidates.extend([(*p,1)for p in plants(s)])
    labels=[];counts=collections.Counter()
    for x,y,a,b,k,c in candidates:
        x0,y0=max(x,left),max(y,top);x1,y1=min(x+a,left+d),min(y+b,top+d)
        if min(x1-x0,y1-y0)<4:continue
        poly=encode((sem[y0:y1,x0:x1]==k).astype('uint8'),x0-left,y0-top,d,d)
        if poly:
            labels.append(str(c)+' '+poly);counts['weed'if c else 'crop']+=1
            if c and max(a,b)<30:counts['tiny']+=1
    dst='hard_'+str(i).zfill(4)
    assert cv2.imwrite(str(DS/'images/train'/(dst+'.jpg')),image[top:top+d,left:left+d],[cv2.IMWRITE_JPEG_QUALITY,97])
    (DS/'labels/train'/(dst+'.txt')).write_text(''.join(f+'\n'for f in labels))
    return {**q,'window':[left,top,d],'dst':dst,'labels':dict(counts)}
def main():
    H.mkdir(exist_ok=True)
    weights=P/'trained/C.pt'
    rows=[(r,s)for r,s in gather() if r['split']=='train']
    if '--smoke'in sys.argv:
        rows=rows[:6]
        print('Smoke',mine(rows,W/'detail/trained/tiny.pt')[:3]);return
    assert len(rows)==2505
    index={r['name']:(r,s) for r,s in rows}
    assert len(index)==len(rows)
    for f in ('val','test'):
        check=json.loads((P/'base'/(f+'.json')).read_text('utf-8-sig'))
        names={q if isinstance(q,str)else q['name'] for q in check}
        assert not {p[:8]for p in names}&{r['session']for r,s in rows}
    cache=H/'mined.json'
    fingerprint=sha(weights.read_bytes())
    if not cache.is_file():
        found=mine(rows,weights)
        cache.write_text(json.dumps(dict(parent=fingerprint,rows=found)))
    data=json.loads(cache.read_text())
    assert data['parent']==fingerprint
    found=data['rows']
    (H/'background.json').write_text(json.dumps([q for q in found if q['kind']=='background']))
    selected=choose(found)
    assert selected
    tiny=W/'detail/tiny'
    for folder in ('images','labels'):
        dest=DS/folder/'train';dest.mkdir(parents=True,exist_ok=True)
        for source in (tiny/folder/'train').glob('*'):
            target=dest/source.name
            if target.exists():continue
            try:os.link(source,target)
            except OSError:shutil.copyfile(source,target)
    jobs=[(i,*index[q['name']],q) for i,q in enumerate(selected)]
    with ThreadPoolExecutor(max_workers=4)as pool:manifest=list(pool.map(stage,jobs))
    (H/'windows.json').write_text(json.dumps(manifest,indent=1))
    (DS/'data.yaml').write_text(f'path: "{DS.as_posix()}"\ntrain: images/train\nval: "{(tiny/"images/val").as_posix()}"\nnames:\n  0: crop\n  1: weed\n')
    stats=dict(parent=fingerprint,train_frames=len(rows),tiles=len(rows)*8,eligible=collections.Counter(q['kind']for q in found),selected=collections.Counter(q['kind']for q in selected),added_labels=sum((collections.Counter(q['labels'])for q in manifest),collections.Counter()),windows=2151+len(selected))
    print(stats);(H/'summary.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':main()
