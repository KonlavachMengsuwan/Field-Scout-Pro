"""Adapt the newly trained leaf model to maize fields using training images only.

Run from repository root with: python seven/adapt.py field soy blade
See SOURCES.md for attribution. Polygon sketches are sparse training cues,
not reference annotations. All untraced plant pixels in real crops are ignored.
"""
import cv2, json, math, sys
from pathlib import Path
import numpy as np
from prepare import encode

here=Path(__file__).resolve().parent
S=352
def generate(field,soy,out):
    out.mkdir(exist_ok=True,parents=True)
    rnd=np.random.default_rng(907)
    names=json.loads((field/'keys.json').read_text())['train']
    bank=np.load(field/'train.npy',mmap_mode='r')
    records=[]
    pool=[[],[],[]]
    sketches={}
    for cls,f in enumerate(['blades.json','broad.json'],1):
        for ann in json.loads((here/f).read_text(encoding='utf-8-sig'))['leaves']:
            key=names.index(ann['file'])
            item=bank[key]
            p=np.array(ann['polygon'],np.int32)
            m=np.zeros(item.shape[:2],np.uint8)
            cv2.fillPoly(m,[p],1)
            mask=(item[...,4]==ann['id'])&(item[...,3]==cls)&(m>0)
            if mask.sum()<18:continue
            y,x=np.nonzero(mask)
            a,b,c,d=x.min(),y.min(),x.max()+1,y.max()+1
            color=np.array(item[b:d,a:c,:3])
            pool[cls].append((color,mask[b:d,a:c].astype(np.uint8)))
            sketches.setdefault(key,[]).append((cls,ann['id'],mask))
    print('Polygons after clipping',list(map(len,pool[1:])),flush=True)
    # Samples from the actual photographs, centered on different labeled plants.
    for key,rows in sketches.items():
        item=bank[key]
        cls=np.zeros((600,600),np.uint8)
        ids=cls.copy()
        cls[item[...,3]!=0]=255
        for i,(category,parent,mask) in enumerate(rows,1):
            ids[mask]=i
            cls[mask]=category
        t=encode(item[...,:3],cls,ids)
        for parent in sorted(set(x[1] for x in rows)):
            y,x=np.nonzero((item[...,4]==parent)&(ids>0))
            for _ in range(3):
                a=int(np.clip(x.mean()-S/2+rnd.integers(-74,75),0,600-S))
                b=int(np.clip(y.mean()-S/2+rnd.integers(-74,75),0,600-S))
                records.append(t[b:b+S,a:a+S].copy())
    nreal=len(records)
    # Composite rotated blade and leaf cutouts over training soil. Keep the
    # last visible label at overlaps and skip hidden or ambiguous pixels.
    for _ in range(192):
        item=bank[rnd.integers(len(bank))]
        y,x=rnd.integers(0,601-S,2)
        patch=item[y:y+S,x:x+S]
        image=patch[...,:3].copy()
        cls=np.where(patch[...,3]>0,255,0).astype(np.uint8)
        ids=np.zeros_like(cls)
        number=0
        for _ in range(rnd.integers(5,13)):
            u,v=rnd.integers(0,S,2)
            cat=int(rnd.integers(1,3))
            scale=rnd.uniform(.56,1.3)
            offset=rnd.uniform(0,360)
            n=int(rnd.integers(3,8))
            for j in range(n):
                im,mask=pool[cat][rnd.integers(len(pool[cat]))]
                yy,xx=np.nonzero(mask)
                xy=np.float32([xx,yy]).T.copy()
                vx,vy,x0,y0=cv2.fitLine(xy,cv2.DIST_L2,0,.01,.01).ravel()
                angle=offset+360*j/n+rnd.normal(0,14)
                direction=math.degrees(math.atan2(vy,vx))+180*int(rnd.integers(2))
                length=max(mask.shape)*.45*scale
                M=cv2.getRotationMatrix2D((float(x0),float(y0)),direction-angle,scale*rnd.uniform(.8,1.25))
                M[:,2]+=np.array([u+length*math.cos(math.radians(angle))-x0,v+length*math.sin(math.radians(angle))-y0])
                cover=cv2.warpAffine(mask.astype(np.float32),M,(S,S))
                visible=cover>.46
                if visible.sum()<12:continue
                number+=1
                obj=cv2.warpAffine(im,M,(S,S),borderMode=cv2.BORDER_REPLICATE)
                obj=np.clip(obj.astype(np.float32)*rnd.uniform(.81,1.21),0,255)
                alpha=cv2.GaussianBlur(cover,(3,3),.65)[...,None]
                chosen=alpha[...,0]>.005
                image[chosen]=(image[chosen]*(1-alpha[chosen])+obj[chosen]*alpha[chosen]).astype(np.uint8)
                cls[visible]=cat
                ids[visible]=number
        records.append(encode(image,cls,ids))
    # Preserve varied leaf geometry during adaptation. In this branch both
    # foreground channels are merged, so no soybean/cotton name is inferred.
    source=np.load(soy/'targets.npy',mmap_mode='r')
    for i in rnd.permutation(len(source))[:64]:
        a,b=rnd.integers(0,source.shape[2]-S+1),rnd.integers(0,source.shape[1]-S+1)
        records.append(source[i,b:b+S,a:a+S].copy())
    output=np.lib.format.open_memmap(out/'targets.npy',mode='w+',dtype=np.float16,shape=(len(records),S,S,9))
    for j,item in enumerate(records):output[j]=item
    output.flush()
    print('Training windows',nreal,192,64,'total',len(records),flush=True)

if __name__=='__main__':generate(*map(Path,sys.argv[1:4]))
