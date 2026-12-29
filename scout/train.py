"""Train an independent compact three-class segmenter. No imported weights."""
import argparse, csv, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

WIDTHS = (8,16,24,40,64,80)
SEED = 5289

def layer(a,b,k=3):
    return nn.Sequential(nn.Conv2d(a,b,k,padding=k//2,bias=False),nn.BatchNorm2d(b),nn.ReLU())

class Scout(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        prev=3
        for c in WIDTHS:
            self.down.append(nn.Sequential(layer(prev,c),layer(c,c)))
            prev=c
        for c in reversed(WIDTHS[:-1]):
            self.up.append(nn.ModuleList([layer(prev,c,1),layer(2*c,c),layer(c,c)]))
            prev=c
        self.head=nn.Conv2d(prev,3,1)

    def forward(self,x):
        saved=[]
        for i,b in enumerate(self.down):
            if i: x=F.max_pool2d(x,2)
            x=b(x)
            saved.append(x)
        for i,(shrink,fuse,out) in enumerate(self.up):
            x=F.interpolate(shrink(x),scale_factor=2,mode='nearest')
            x=out(fuse(torch.cat([x,saved[-2-i]],dim=1)))
        return self.head(x)

def normalize(x):
    return (x-0.40)*4.

def inputs(batch):
    return normalize(batch[...,:3].permute(0,3,1,2).float()/255.).contiguous(memory_format=torch.channels_last)

def augment(arr,ids,side,maize):
    n=len(ids)
    dev=arr.device
    extra=arr.shape[1]-side+1
    dy,dx=torch.randint(extra,(2,n,1,1),device=dev)
    flip=torch.randint(2,(2,n,1,1),device=dev)
    v=torch.arange(side,device=dev)
    a=dy+torch.where(flip[0].bool(),v[:,None],side-1-v[:,None])
    b=dx+torch.where(flip[1].bool(),v[None,:],side-1-v[None,:])
    batch=arr[ids[:,None,None],a,b]
    if np.random.rand() < .5: batch=batch.transpose(1,2)
    raw=batch[...,:3].float()/255.
    def jitter(t,channels=1):
        return (torch.rand((n,1,1,channels),device=dev)*2.-1.)*t
    factor=1.+jitter(.22 if maize else .12)
    raw=raw.pow(1.+jitter(.35 if maize else .15))*factor
    raw=raw*(1.+jitter(.052 if maize else .036,3))+jitter(.035)
    x=normalize(raw.clamp_(0,1).permute(0,3,1,2)).contiguous(memory_format=torch.channels_last)
    return x,batch[...,3].long()

def train(root,crop,epochs,bs,side):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=True
    dev='cuda'
    arr=torch.from_numpy(np.load(root/'train.npy')).to(dev)
    assert arr.ndim==4 and arr.shape[1]==arr.shape[2] and arr.shape[3]==4
    model=Scout().to(dev,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.005,fused=True)
    steps=math.ceil(len(arr)/bs)
    lr=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.003,epochs=epochs,steps_per_epoch=steps,pct_start=.09,cycle_momentum=False)
    scaler=torch.amp.GradScaler('cuda',init_scale=512.)
    w=torch.tensor([.50,1.,1.4],device=dev)
    start=time.time()
    print('Training',crop,tuple(arr.shape),'parameters',sum(p.numel() for p in model.parameters()),flush=True)
    log=root/'curve.csv'
    with log.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['epoch','steps','loss','lr'])
        for epoch in range(epochs):
            model.train()
            losses=[]
            for ids in torch.randperm(len(arr),device=dev).split(bs):
                x,y=augment(arr,ids,side,crop=='maize')
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    scores=model(x)
                scores=scores.float()
                ce=F.cross_entropy(scores,y,weight=w,ignore_index=255)
                p=scores.softmax(1)[:,1:]*((y!=255).unsqueeze(1))
                g=torch.stack([y==1,y==2],dim=1).float()
                s=(0,2,3)
                dice=1.-((2*(p*g).sum(s)+1)/(p.sum(s)+g.sum(s)+1)).mean()
                loss=ce+.55*dice
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
                scaler.step(opt)
                scaler.update()
                lr.step()
                losses.append(loss.detach())
            loss=float(torch.stack(losses).mean())
            assert math.isfinite(loss)
            writer.writerow([epoch+1,steps,round(loss,7),lr.get_last_lr()[0]])
            f.flush()
            if epoch%3==0 or epoch==epochs-1:
                print(epoch+1,round(loss,5),round(time.time()-start,1),'s',flush=True)
                torch.save(model.state_dict(),root/'model.pt')

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('crop',choices=['beet','maize'])
    arg.add_argument('root',type=Path)
    opt=arg.parse_args()
    train(opt.root,opt.crop,36 if opt.crop=='beet' else 150,16,320)
