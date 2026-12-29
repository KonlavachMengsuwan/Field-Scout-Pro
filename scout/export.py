"""Fold BN, pack float16 filters and export a three-class Scout checkpoint."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils import fuse_conv_bn_eval
from train import Scout

def pack(model):
    arrays=[]
    for group in [*model.down,*model.up]:
        for block in group:
            conv=fuse_conv_bn_eval(block[0],block[1])
            kernel=conv.weight.detach().numpy()
            co,ci,k,_=kernel.shape
            kernel=kernel.reshape(co//8,8,ci,k,k).transpose(0,3,4,2,1)
            arrays.extend((conv.bias.detach().numpy(),kernel))
    arrays.extend((model.head.bias.detach().numpy(),model.head.weight.detach().numpy()))
    values=np.concatenate([a.ravel() for a in arrays]).astype('<f2')
    assert np.isfinite(values).all()
    return values

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    model=Scout().eval()
    model.load_state_dict(torch.load(args.checkpoint,weights_only=True,map_location='cpu'))
    data=pack(model)
    args.output.write_bytes(data.tobytes())
    print('Floats',len(data),'SHA-256',hashlib.sha256(data.tobytes()).hexdigest())
