"""Transform SoyCotton rasters into dense supervision identical to the plant model."""
import numpy as np
from pathlib import Path
import sys
from prepare import encode
def prepare(root):
    train=np.load(root/'train.npy',mmap_mode='r')
    out=np.lib.format.open_memmap(root/'targets.npy',dtype=np.float16,mode='w+',shape=(*train.shape[:-1],9))
    for j,img in enumerate(train):
        out[j]=encode(img[...,:3],img[...,3],img[...,4])
        if j%100==0:print(j,'/',len(train))
    out.flush()
    print(out.shape,flush=True)
if __name__=='__main__':prepare(Path(sys.argv[1]))
