"""Prepare PhenoBench 1.1 RGB images and semantic labels for the browser model."""
import sys
import zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import local
import cv2
import numpy as np

def prepare(archive, dest):
    cv2.setNumThreads(1)
    dest.mkdir(parents=True,exist_ok=True)
    state=local()
    def read(name):
        if not hasattr(state,'z'): state.z=zipfile.ZipFile(archive)
        def decode(path):
            return cv2.imdecode(np.frombuffer(state.z.read(path),np.uint8),cv2.IMREAD_UNCHANGED)
        im=decode(name)
        label=decode(name.replace('/images/','/semantics/'))
        assert im.shape==(1024,1024,3) and label.max()<=4
        rgb=cv2.resize(im,(512,512),interpolation=cv2.INTER_AREA)[:,:,::-1]
        y=np.array([0,1,2,1,2],np.uint8)[label[1::2,1::2]]
        return np.dstack((rgb,y))
    with zipfile.ZipFile(archive) as z, ThreadPoolExecutor(max_workers=8) as pool:
        for split in ('train','val'):
            names=sorted(n for n in z.namelist() if '/'+split+'/images/' in n and n.endswith('.png') and not n.endswith('05-15_00114_P0030943.png'))
            assert len(names)=={'train':1407,'val':771}[split]
            arr=np.lib.format.open_memmap(dest/(split+'.npy'),dtype=np.uint8,mode='w+',shape=(len(names),512,512,4))
            for i,data in enumerate(pool.map(read,names)):
                arr[i]=data
                if i%250==0:print(split,i,flush=True)
            arr.flush()
            print(split,arr.shape,flush=True)
            del arr

if __name__=='__main__': prepare(Path(sys.argv[1]),Path(sys.argv[2]))
