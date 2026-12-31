"""Independent audit of split identities, training-only negatives and detector replay pairs."""
import sys,math,os,hashlib,collections,json
from pathlib import Path
import cv2,numpy as np
P=Path(__file__).resolve().parent
os.chdir(P)
sys.path.insert(0,str(P/'kit/work/detail'))
from sources import gather,crops
def load(x):return json.loads(Path(x).read_text('utf-8-sig'))
def audit():
    rows={r['name']:(r,s) for r,s in gather()if r['split']=='train'}
    assert len(rows)==2505
    splits={'train':[r for r,s in rows.values()],'val':load('base/val.json'),'test_including_supplement':load('base/test.json')}
    counts={}
    for k,data in splits.items():
        counts[k]={t:len({q[t] for q in data})for t in ('name','session','sha256')}
        assert counts[k]['name']==counts[k]['sha256']==len(data)
        for label,other in splits.items():
            if k==label:continue
            for t in ('name','session','sha256'):assert not {q[t]for q in data}&{q[t]for q in other}
    extra=load('hard/windows.json')
    allbg=load('hard/background.json')
    from_c=load('hard/mined.json')
    assert from_c['parent']==hashlib.sha256(Path('trained/C.pt').read_bytes()).hexdigest()
    assert [q for q in from_c['rows']if q['kind']=='background']==allbg
    keys={(q['name'],tuple(q['box']),q['score'],q['kind'])for q in from_c['rows']}
    selected=set()
    for q in extra:
        assert q['score']>=.08
        assert (q['name'],tuple(q['box']),q['score'],q['kind'])in keys
        assert (q['name'],q['kind'])not in selected
        selected.add((q['name'],q['kind']))
        l,t,d=q['window'];x,y,a,b=q['box']
        assert l<=x<a<=l+d and t<=y<b<=t+d
    assert max(collections.Counter((q['name'][:8],q['kind'])for q in extra).values())<=12
    requested=collections.defaultdict(list)
    for q in from_c['rows']:requested[q['name']].append(q)
    valid=collections.Counter()
    for name,group in requested.items():
        rec,s=rows[name]
        buf=rec['mask'].read_bytes();assert hashlib.sha256(buf).hexdigest()==rec['mask_sha256']
        mask=cv2.imdecode(np.frombuffer(buf,np.uint8),-1)
        h,w=mask.shape
        xy=[]
        for a in s.get('ground_truth',{}).get('detections',[]):
            x,y,r,b=[round(u*v)for u,v in zip(a['bounding_box'],(w,h,w,h))]
            xy.append([x,y,x+r,y+b])
        for q in group:
            x,y,a,b=q['box']
            patch=mask[y:b,x:a]
            overlaps=[z for z in xy if z[0]<a and z[2]>x and z[1]<b and z[3]>y]
            if q['kind']=='background':
                assert not overlaps and patch.max()==0
            else:
                assert q['kind']=='crop'
                assert len(set(map(tuple,overlaps)))==1
                u,v,r,d=overlaps[0]
                kinds={c['kind']for c in crops(s)if [c['x'],c['y'],c['x']+c['a'],c['y']+c['b']]==overlaps[0]}
                assert len(kinds)==1
                assert (min(r,a)-max(u,x))*(min(d,b)-max(v,y))>=patch.size*.45
                assert set(np.unique(patch))<=kinds|{0}
                assert np.count_nonzero(patch)>=.22*patch.size
            valid[q['kind']]+=1
    stats={'distinct':counts,'cross_split_overlap':0,'checked_detections':dict(valid),'training_additions':len(extra),'distinct_photos_in_additions':len({q['name']for q in extra})}
    Path('evidence').mkdir(exist_ok=True)
    Path('evidence/training-audit.json').write_text(json.dumps(stats,indent=2))
    print(stats)
if __name__=='__main__':audit()
