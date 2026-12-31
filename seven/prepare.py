"""Transform CC BY 4.0 WeedsGalore labels and RGB bands into supervised targets.

E. Celikkan, T. Kunzmann, Y. Yeskaliyev, S. Itzerott, N. Klein and M. Herold.
WeedsGalore, WACV 2025. https://github.com/GFZ/weedsgalore
https://creativecommons.org/licenses/by/4.0/
The delivered model uses RGB, a three-class map, centroid heat, 2-D displacement
and an inner edge target. Only ID 255 is ambiguous and is ignored for instances.
"""
from pathlib import Path
import numpy as np
import cv2, sys, json
from zipfile import ZipFile

def encode(rgb,labels,ids):
    h,w=labels.shape
    # Raw pixels, class, center heat, x/y displacements in px, contour target, valid ID.
    t=np.zeros((h,w,9),np.float16)
    t[:,:,:3]=rgb
    t[:,:,3]=labels
    t[:,:,7]=(ids!=cv2.erode(ids,np.ones((3,3),np.uint8)))|(ids!=cv2.dilate(ids,np.ones((3,3),np.uint8)))
    t[:,:,8]=(ids>0)&(ids!=255)
    maps=np.zeros((h,w),np.float32)
    y,x=np.nonzero(t[:,:,8])
    tag=ids[y,x]
    count=np.bincount(tag,minlength=256)
    cx=np.bincount(tag,weights=x,minlength=256)/np.maximum(count,1)
    cy=np.bincount(tag,weights=y,minlength=256)/np.maximum(count,1)
    t[y,x,5]=cx[tag]-x
    t[y,x,6]=cy[tag]-y
    for i in np.flatnonzero(count>=9):
        r=min(7.,max(2.,np.sqrt(count[i])*.17))
        d=int(np.ceil(3*r))
        a,b=int(round(cx[i])),int(round(cy[i]))
        xp,yp=max(0,a-d),max(0,b-d)
        region=maps[yp:b+d+1,xp:a+d+1]
        yy,xx=np.ogrid[yp:yp+region.shape[0],xp:xp+region.shape[1]]
        np.maximum(region,np.exp(-((xx-a)**2+(yy-b)**2)/(2*r*r)),out=region)
    t[:,:,4]=maps
    return t

def main(archive,root):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scout'))
    from make_maize import check_archive, read_splits, convert, read_band
    check_archive(archive)
    root.mkdir(exist_ok=True,parents=True)
    with ZipFile(archive) as z:
        splits=read_splits(z)
        (root/'keys.json').write_text(json.dumps(splits))
        for split,names in splits.items():
            data=convert(z,names)
            ids=np.stack([read_band(z,n[:10]+'/instances/'+n+'.png',np.uint8) for n in names])
            a=np.concatenate((data,ids[:,:,:,None]),-1)
            np.save(root/(split+'.npy'),a)
            if split=='train':
                out=np.lib.format.open_memmap(root/'targets.npy',dtype=np.float16,mode='w+',shape=(*data.shape[:-1],9))
                for j,img in enumerate(a):
                    out[j]=encode(img[...,:3],img[...,3],img[...,4])
                out.flush()
            print(split,len(a),'images',int(np.count_nonzero(ids==255)),'ignored ID pixels',flush=True)

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
