"""Train at multiple scales on 97 real potato images, replay other crops and place grouped plants."""
from sources import *
from concurrent.futures import ThreadPoolExecutor
P=R/'potatoes'
root=R/'potato'
def pic(r,s):
    assert sha(r['file'].read_bytes())==r['sha256'] and sha(r['mask'].read_bytes())==r['mask_sha256']
    rgb=cv2.imread(str(r['file']));sem=cv2.imread(str(r['mask']),-1)
    assert rgb.shape[:2]==sem.shape
    crop=crops(s);objs=[]
    for j,u in enumerate(crop):u['index']=j
    for u in crop:
        x,y,a,b,k=u['x'],u['y'],u['a'],u['b'],u['kind']
        if min(a,b)<5:continue
        region=split_mask((sem[y:y+b,x:x+a]==k).astype('uint8'),u,crop)
        objs.append((u['id'],x,y,region))
    for x,y,a,b,k in plants(s):
        if min(a,b)>=5:objs.append((8,x,y,(sem[y:y+b,x:x+a]==k).astype('uint8')))
    return rgb,objs
def save(img,objs,tag,sp,kind):
    h,w=img.shape[:2]
    items=[];summary=collections.Counter()
    for c,x,y,mask in objs:
        b,a=mask.shape
        l,t=max(0,x),max(0,y);u,v=min(w,x+a),min(h,y+b)
        if min(u-l,v-t)<5:continue
        poly=encode(mask[t-y:v-y,l-x:u-x],l,t,w,h)
        if poly:
            items.append(str(c)+' '+poly)
            summary['potatoes' if c==4 else 'weeds' if c==8 else 'other']+=1
    assert cv2.imwrite(str(root/'images'/sp/(tag+'.jpg')),img,[cv2.IMWRITE_JPEG_QUALITY,97])
    (root/'labels'/sp/(tag+'.txt')).write_text(''.join(f+'\n'for f in items))
    return (kind,summary)
def part(img,objs,l,t,d):
    return img[t:t+d,l:l+d].copy(),[(c,x-l,y-t,m.copy())for c,x,y,m in objs if x<l+d and y<t+d and x+m.shape[1]>l and y+m.shape[0]>t]
def window(img,objs,obj,d,rng):
    c,x,y,mat=obj
    h,w=img.shape[:2]
    b,a=mat.shape
    d=min(h,w,d)
    l=max(0,min(w-d,int(x+a*.5-d*rng.uniform(.25,.75))))
    t=max(0,min(h-d,int(y+b*.5-d*rng.uniform(.25,.75))))
    return part(img,objs,l,t,d)
def place(img,objs,patch,mask,l,t):
    b,a=mask.shape
    for c,x,y,m in objs:
        X,Y=max(x,l),max(y,t);A,B=min(x+m.shape[1],l+a),min(y+m.shape[0],t+b)
        if X<A and Y<B:m[Y-y:B-y,X-x:A-x][mask[Y-t:B-t,X-l:A-l]>0]=0
    alpha=cv2.GaussianBlur(mask.astype('float32'),(5,5),.72)[:,:,None]
    target=img[t:t+b,l:l+a]
    target[:]=(1-alpha)*target+alpha*patch
    objs.append((4,l,t,mask))
def synth(template,objects,rng,j):
    h,w=template.shape[:2]
    d=min(h,w,rng.randint(560,985))
    l,t=rng.randint(0,w-d),rng.randint(0,h-d)
    img,objs=part(template,objects,l,t,d)
    size=rng.choice([55,75,90,120,155,190,224])
    dx,dy=rng.choice([(1,0),(0,1)])
    for group in range(1+(size<145)):
        ax,ay=rng.uniform(.29,.55)*d,rng.uniform(.28,.55)*d
        if group:ax,ay=(.61*d,.79*d)if dx else(.79*d,.61*d)
        bank=rng.choice(banks)
        for pos in (-1,0,1):
            patch,mask=rng.choice(bank)
            if rng.random()<.5:patch,mask=cv2.flip(patch,1),cv2.flip(mask,1)
            k=rng.randrange(4)
            patch=np.rot90(patch,k).copy();mask=np.rot90(mask,k).copy()
            scale=min(1.9,size*rng.uniform(.73,1.18)/max(mask.shape))
            a,b=[int(round(scale*z))for z in mask.shape[::-1]]
            if min(a,b)<12:continue
            mask=cv2.resize(mask,(a,b),interpolation=cv2.INTER_NEAREST)
            patch=cv2.resize(patch,(a,b),interpolation=cv2.INTER_LINEAR)
            patch=np.clip(patch*rng.uniform(.78,1.15),0,255).astype('uint8')
            x=int(ax-a/2+(pos*.63*dx+rng.uniform(-.12,.12))*size)
            y=int(ay-b/2+(pos*.63*dy+rng.uniform(-.12,.12))*size)
            if x<0 or y<0 or x+a>=d or y+b>=d:continue
            place(img,objs,patch,mask,x,y)
    return img,objs
def convert(pair):
    (r,s),kind=pair;name=r['name'][:-4];sp=r['split'];rng=random.Random('potato'+name)
    rgb,objs=pic(r,s)
    arr=[save(rgb,objs,name,sp,kind)]
    if kind=='field':
        positives=[v for v in objs if v[0]==4]
        if positives:
            rng.shuffle(positives)
            for i in range(3):
                obj=positives[i%len(positives)]
                side=max(rng.randint(435,1000),int(max(obj[3].shape)*rng.uniform(1.3,2)))
                im,oo=window(rgb,objs,obj,side,rng)
                arr.append(save(im,oo,name+'_zoom'+str(i),sp,'zoom'))
    elif kind=='backdrop':
        for i in range(2):
            im,oo=synth(rgb,objs,rng,i)
            arr.append(save(im,oo,name+'_group'+str(i),sp,'group'))
    return arr
def main():
    global banks
    for sp in ('train','val'):
        for d in ('images','labels'):(root/d/sp).mkdir(parents=True,exist_ok=True)
    records={r['name']:(r,s)for r,s in gather()}
    pos=[];neg=[];val=[];blank=[];banks=[]
    for r,s in records.values():
        a=crops(s)
        if r['split']=='val':val.append(((r,s),'validation'))
        elif any(t['id']==4 for t in a):
            pos.append(((r,s),'field'))
            img,objects=pic(r,s);h,w=img.shape[:2];bank=[]
            for c,x,y,m in objects:
                b,z=m.shape
                if c!=4 or min(x,y,w-x-z,h-y-b)<2 or min(b,z)<32 or m.mean()<.27:continue
                bank.append((img[y:y+b,x:x+z].copy(),m))
            if bank:banks.append(bank)
        elif not a:blank.append(((r,s),'backdrop'))
        else:neg.append(((r,s),'comparison'))
    assert len(pos)==97
    rng=random.Random(582107)
    jobs=pos+rng.sample(blank,155)+rng.sample(neg,235)+val
    summary=collections.defaultdict(collections.Counter)
    with ThreadPoolExecutor(max_workers=6)as pool:
        for i,result in enumerate(pool.map(convert,jobs)):
            for kind,counts in result:
                summary[kind].update(counts);summary[kind]['windows']+=1
            if i%150==0:print(i,flush=True)
    (R/'potato-summary.json').write_text(json.dumps(summary,indent=2))
    names=[r['common'].lower()for r in json.loads((W/'cropid/classes.json').read_text('utf8'))]+['weed']
    (root/'data.yaml').write_text(f'path: "{root.as_posix()}"\ntrain: images/train\nval: images/val\nnames:\n'+''.join(f'  {j}: {s}\n' for j,s in enumerate(names)))
    print('Donor cutouts',sum(len(b)for b in banks),summary,flush=True)
if __name__=='__main__':main()
