"""Read the CC BY 4.0 processed PNGs of PS-Plant (Scorza et al., 2019).
Use the original ZIP or just its grayscale, leaf label and directory ranges.
No raw camera sessions, contact or registration required.
"""
import hashlib,json,sys,zipfile
from pathlib import Path
from urllib.request import Request,urlopen
import cv2,numpy as np

URL='https://datashare.ed.ac.uk/server/api/core/bitstreams/3db389a2-8b15-4111-a888-6418f67d3f8a/content'
TOTAL=7112753857
PARTS=[('ps.dir',TOTAL-1500000,TOTAL,'7518b8801a3fa6bccb37985cfdce33a629e752fcb774d4903dff93e62d9ebe25'),
       ('ps.bin',477249792,508358633,'cc4a6edd3dd00a6d7561de6846a6e320dc2a084617e93c77c1107a6bd4c88059')]

def segments(root):
    root.mkdir(exist_ok=True,parents=True)
    for name,start,end,expected in PARTS:
        path=root/name
        if not path.exists():
            req=Request(URL,headers={'Range':f'bytes={start}-{end-1}'})
            with urlopen(req,timeout=180) as r:
                if r.status!=206 or r.headers['Content-Range']!=f'bytes {start}-{end-1}/{TOTAL}':
                    raise RuntimeError('The archive changed or byte ranges are unavailable. Supply the original ZIP.')
                data=r.read(end-start+1)
        else:
            data=path.read_bytes()
        if len(data)!=end-start or hashlib.sha256(data).hexdigest()!=expected:
            raise ValueError(f'Check the PS-Plant source file {name}')
        if not path.exists():path.write_bytes(data)
        yield start,data

class PartialZip:
    """Expose just the checked byte ranges in their original ZIP positions."""
    def __init__(self,root):
        self.parts=list(segments(root))
        self.pos=0
    def tell(self):return self.pos
    def seekable(self):return True
    def seek(self,offset,whence=0):
        self.pos=(0,self.pos,TOTAL)[whence]+offset
        return self.pos
    def read(self,n=-1):
        for start,data in self.parts:
            i=self.pos-start
            if 0<=i<len(data):
                out=data[i:] if n<0 else data[i:i+n]
                self.pos+=len(out)
                return out
        if self.pos==TOTAL:return b''
        raise ValueError('Requested data outside the processed PNGs')

def frame(z,key):
    def read(k):
        a=z.read(k)
        return cv2.imdecode(np.frombuffer(a,'B'),cv2.IMREAD_UNCHANGED),hashlib.sha256(a).digest()
    g,gh=read('Grayscale images/'+key+'_grayscale.png')
    b,bh=read('Ground truth (leaf labels)/'+key+'_label.png')
    assert b.shape[:2]==g.shape==(560,650)
    code=b[...,0].astype('i')+256*b[...,1].astype('i')+65536*b[...,2].astype('i')
    ids,inv=np.unique(code,return_inverse=True)
    assert ids[0]==0 and 2<len(ids)<=21
    m=inv.reshape(g.shape).astype('B')
    yy,xx=np.where(m>0)
    span=max(np.ptp(xx),np.ptp(yy))+1
    y,x=np.mgrid[:128,:128].astype('f')
    u=((x-63.5)*(span/104.)+.5*(xx.min()+xx.max())).astype('f')
    v=((y-63.5)*(span/104.)+.5*(yy.min()+yy.max())).astype('f')
    mask=cv2.remap(m,u,v,cv2.INTER_NEAREST)
    gray=cv2.remap(g,u,v,cv2.INTER_LINEAR).astype('f')
    # Fixed pseudocolor, approximating the channel scales of training vegetation.
    # No field validation or test image is used to set these color levels.
    lo,mid,hi=np.percentile(gray[mask>0],[5,50,95])
    scale=np.clip((gray-mid)/max(10.,(hi-lo)/2),-2,2)
    rgb=np.clip(np.rint([75,113,85]+scale[...,None]*np.array([34,48,41])),0,255)
    remaining=np.unique(mask[mask>0])
    crop=np.dstack((rgb,mask>0,mask)).astype('B')
    return crop,len(ids)-1,len(remaining),gh+bh

def build(root,archive=None):
    root.mkdir(exist_ok=True,parents=True)
    report={'source':'https://doi.org/10.7488/ds/2514','license':'CC BY 4.0','panels':{}}
    with zipfile.ZipFile(archive or PartialZip(root)) as z:
        keys=sorted(k.split('/')[-1][:-10] for k in z.namelist()
                    if k.startswith('Ground truth (leaf labels)/') and k.endswith('_label.png'))
        assert len(set(keys))==len(keys)==221
        for split,prefix,count in [('november','2017-11',143),('june','2017-06',78)]:
            records=[]
            bank=[]
            digest=hashlib.sha256()
            for k in keys:
                if not k.startswith(prefix):continue
                crop,a,b,d=frame(z,k)
                digest.update(d)
                bank.append(crop)
                records.append([k,a,b])
            assert len(bank)==count
            np.save(root/(split+'.npy'),np.stack(bank))
            stat=dict(frames=count,original=sum(r[1] for r in records),
                      retained=sum(r[2] for r in records),sha256=digest.hexdigest())
            print(split,stat,flush=True)
            report['panels'][split]={**stat,'framesAndCounts':records}
    (root/'source.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':build(Path(sys.argv[1]),*sys.argv[2:])
