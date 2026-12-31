"""Two small U-Nets initialized independently from random values. No external weights."""
from pathlib import Path
import math, csv, time, sys
import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from export import pack, WIDTHS

def block(a,b,k=3):
    return nn.Sequential(nn.Conv2d(a,b,k,padding=k//2,bias=False),nn.BatchNorm2d(b),nn.ReLU())

class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.down,self.up=nn.ModuleList(),nn.ModuleList()
        a=3
        for b in WIDTHS:
            self.down.append(nn.Sequential(block(a,b),block(b,b)))
            a=b
        for b in WIDTHS[-2::-1]:
            self.up.append(nn.ModuleList((block(a,b,1),block(b*2,b),block(b,b))))
            a=b
        self.head=nn.Conv2d(a,7,1)

    def forward(self,x):
        saved=[]
        for i,b in enumerate(self.down):
            x=b(F.max_pool2d(x,2) if i else x)
            saved.append(x)
        for (reduce,merge,refine),skip in zip(self.up,reversed(saved[:-1])):
            x=F.interpolate(reduce(x),scale_factor=2,mode='nearest')
            x=refine(merge(torch.cat([x,skip],1)))
        return self.head(x)

def sample(arr,ids,s,bright=True):
    n=len(ids)
    dev=arr.device
    x0=torch.randint(arr.shape[2]-s+1,(n,1,1),device=dev)
    y0=torch.randint(arr.shape[1]-s+1,(n,1,1),device=dev)
    flip=torch.randint(2,(2,n,1,1),device=dev).bool()
    v=torch.arange(s,device=dev)
    xx=x0+torch.where(flip[0],s-1-v,v)
    yy=y0+torch.where(flip[1],s-1-v[:,None],v[:,None])
    t=arr[ids[:,None,None],yy,xx].float()
    t[...,5]*=(1-2*flip[0].float())
    t[...,6]*=(1-2*flip[1].float())
    if np.random.rand()<.5:
        t=t.transpose(1,2)
        t[...,5:7]=t[...,5:7].flip(-1)
    def rand(k,c=1):return (torch.rand((n,1,1,c),device=dev)*2-1)*k
    x=t[...,:3]/255
    x=x.pow(1+rand(.35 if bright else .21))*(1+rand(.22))*(1+rand(.056,3))+rand(.032)
    if np.random.rand()<.25:x+=torch.randn_like(x)*.013
    x=((x.clamp_(0,1)-.4)*4).permute(0,3,1,2).contiguous(memory_format=torch.channels_last)
    return x,t

def loss_fn(scores,t,w):
    y=t[...,3].long()
    cls=scores[:,:3]
    ce=F.cross_entropy(cls,y,weight=w,ignore_index=255)
    valid=(y!=255)
    p=cls.softmax(1)[:,1:]*valid[:,None]
    g=torch.stack([y==1,y==2],dim=1).float()
    axes=(0,2,3)
    dice=1.-((2*(p*g).sum(axes)+1)/(p.sum(axes)+g.sum(axes)+1)).mean()
    heat=t[...,4]
    # Score the Gaussian center map and the contour, with extra weight near a center.
    h=scores[:,3]
    center=((h.sigmoid()-heat).square()*(1+13*heat)*valid).sum()/valid.sum().clamp_min(1)
    inst=t[...,8]
    diff=F.smooth_l1_loss(scores[:,4:6].permute(0,2,3,1),t[...,5:7]/64.,reduction='none',beta=.10)
    flow=(diff.sum(3)*inst).sum()/inst.sum().clamp_min(1)
    edge=t[...,7]
    ec=F.binary_cross_entropy_with_logits(scores[:,6],edge,reduction='none')
    wt=(1+6*edge)*valid
    contour=(wt*ec).sum()/wt.sum().clamp_min(1)
    return torch.stack((ce,.6*dice,3.8*center,.75*flow,.23*contour))

def fit(root,kind,own_leaf_checkpoint=None):
    field=kind=='field'
    adapting=kind=='blade'
    seed={'field':7149,'soy':5167,'blade':7027}[kind]
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=True
    dev='cuda'
    arr=torch.from_numpy(np.load(root/'targets.npy')).to(dev)
    assert arr.shape[-1]==9 and arr.dtype==torch.float16
    model=Network().to(dev,memory_format=torch.channels_last)
    if adapting:
        if own_leaf_checkpoint is None:raise ValueError("Supply the freshly trained SoyCotton model.pt")
        model.load_state_dict(torch.load(own_leaf_checkpoint,map_location='cpu',weights_only=True))
    bs,side=16,320
    epochs={'field':192,'soy':48,'blade':32}[kind]
    steps=math.ceil(len(arr)/bs)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.005,fused=True)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.001 if adapting else .003,total_steps=epochs*steps,pct_start=.1,cycle_momentum=False)
    scale=torch.amp.GradScaler('cuda',init_scale=512.)
    w=torch.tensor([.45,1.,1.35] if field else [.55,1.,1.1],device=dev)
    start=time.time()
    print(kind,'seed',seed,'examples',len(arr),'steps',epochs*steps,'parameters',sum(p.numel() for p in model.parameters()))
    with (root/'curve.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['epoch','steps','loss','ce','dice_weighted','centers_weighted','offsets_weighted','edges_weighted','lr'])
        for epoch in range(1,epochs+1):
            model.train()
            records=[]
            for ids in torch.randperm(len(arr),device=dev).split(bs):
                x,t=sample(arr,ids,side,field or adapting)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    scores=model(x)
                losses=loss_fn(scores.float(),t,w)
                scale.scale(losses.sum()).backward()
                scale.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
                scale.step(opt)
                scale.update()
                sch.step()
                records.append(losses.detach())
            vals=torch.stack(records).mean(0).cpu().numpy()
            assert np.isfinite(vals).all()
            writer.writerow([epoch,steps,*[round(float(x),7) for x in [vals.sum(),*vals]],sch.get_last_lr()[0]])
            f.flush()
            if epoch%8==0 or epoch==1 or epoch==epochs:
                print(epoch,round(float(vals.sum()),5),vals.round(4),'elapsed',round(time.time()-start,1),flush=True)
                torch.save(model.state_dict(),root/'model.pt')
                (root/(kind+'.f16')).write_bytes(pack(model))

if __name__=='__main__': fit(Path(sys.argv[1]),sys.argv[2],*sys.argv[3:])
