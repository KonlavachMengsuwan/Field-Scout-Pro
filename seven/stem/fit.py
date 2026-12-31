"""Train attachment vectors and a plant junction heatmap using project models B or D."""
from pathlib import Path
import math,csv,sys,time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import Network
from export import pack

def augment(bank,ids,side=192):
    dev=bank.device
    n=len(ids)
    def rand(k,c=1):return (2*torch.rand((n,1,1,c),device=dev)-1)*k
    edge=bank.shape[1]//2
    side2=side//2
    axis=torch.arange(side,device=dev,dtype=torch.float32)-side2
    ix,iy=axis[None,None,:],axis[None,:,None]
    # Sample inverse of a scaled rotation with optional reflection.
    theta=rand(math.pi)[...,0]
    scale=1+rand(.24)[...,0]
    a,b=theta.cos(),theta.sin()
    sign=torch.where(rand(1)[...,0]>0,1.,-1.)
    shiftx,shifty=rand(32)[...,0],rand(32)[...,0]
    u=edge+shiftx+scale*sign*(a*ix-b*iy)
    v=edge+shifty+scale*(b*ix+a*iy)
    src=bank[ids].permute(0,3,1,2).float()
    grid=torch.stack((u,v),dim=-1)*(2/(bank.shape[1]-1))-1
    rgb=F.grid_sample(src[:,:3],grid,padding_mode='reflection',align_corners=True).permute(0,2,3,1)/255
    t=F.grid_sample(src,grid,mode='nearest',align_corners=True).permute(0,2,3,1)
    # Derive the exact sampled grid coordinates from the hub target.
    rx=edge-t[...,7]-u
    ry=edge-t[...,8]-v
    for k in (5,7):
        x=(t[...,k]+rx)*sign/scale
        y=(t[...,k+1]+ry)/scale
        t[...,k],t[...,k+1]=a*x+b*y,-b*x+a*y
    rgb=rgb.clamp(0,1).pow(1+rand(.28))*(1+rand(.19))*(1+rand(.045,3))+rand(.026)
    if np.random.rand()<.3:rgb+=torch.randn_like(rgb)*.012
    return ((rgb.clamp(0,1)-.4)*4).permute(0,3,1,2).contiguous(memory_format=torch.channels_last),t

def fit(folder,checkpoint,init):
    assert init in ['B','D']
    seed={'B':7153,'D':7154}[init]
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=True
    np.random.seed(seed)
    bank=torch.from_numpy(np.load(folder/'stem.npy')).cuda()
    model=Network()
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model.load_state_dict(state)
    # Transfer centroid filters into both vector heads.
    with torch.no_grad():
        for param in (model.head.weight,model.head.bias):
            param.copy_(param[[0,6,4,5,4,5,3]].clone())
            param[0].neg_()
            param[2:4]*=.75
    model.to('cuda',memory_format=torch.channels_last)
    epochs,bs=104,16
    steps=math.ceil(len(bank)/bs)
    opt=torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.005,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0017,total_steps=epochs*steps,pct_start=.1,cycle_momentum=False)
    scaler=torch.amp.GradScaler('cuda',init_scale=512.)
    out=folder/init
    out.mkdir(exist_ok=True,parents=True)
    start=time.time()
    print('init',init,'seed',seed,'windows',len(bank),'steps',steps*epochs,flush=True)
    with (out/'loss.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['epoch','loss','hub','base','heat','plant','blade','lr'])
        for epoch in range(1,epochs+1):
            values=[]
            for ids in torch.randperm(len(bank),device='cuda').split(bs):
                x,t=augment(bank,ids)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    y=model(x).permute(0,2,3,1).float()
                m,l,h,valid,q,unit=[t[...,k] for k in [3,4,9,10,11,12]]
                def avg(err,wt):
                    return ((err*wt*q).sum((1,2))/wt.sum((1,2)).clamp_min(1)).mean()
                def vec(j,k,w):
                    err=(y[...,j:j+2]*64.-t[...,k:k+2])*unit[...,None]
                    return avg(F.smooth_l1_loss(err,torch.zeros_like(err),beta=.1,reduction='none').sum(-1),w)
                hub=vec(4,7,m)
                base=vec(2,5,l)
                ht=(y[...,6].sigmoid()-h).square()
                heat=avg(ht,valid)+avg(ht,h)
                def binary(logits,flag,w):
                    err=F.binary_cross_entropy_with_logits(logits,flag,reduction='none')
                    return avg(err,w)+avg(err,flag)
                plant=binary(y[...,0],m,t[...,13])
                blade=binary(y[...,1],l,(t[...,13]-m).clamp_min(0)+l)
                terms=torch.stack((hub,base,1.3*heat,.09*plant,.06*blade))
                scaler.scale(terms.sum()).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
                scaler.step(opt)
                scaler.update()
                sched.step()
                values.append(terms.detach())
            row=torch.stack(values).mean(0).cpu().numpy()
            assert np.isfinite(row).all()
            writer.writerow([epoch,*[round(float(x),7) for x in [row.sum(),*row]],sched.get_last_lr()[0]])
            f.flush()
            if epoch%8==0 or epoch==1:
                print(init,epoch,round(float(row.sum()),4),row.round(4),round(time.time()-start,1),flush=True)
        torch.save(model.state_dict(),out/'model.pt')
        (out/'stem.f16').write_bytes(pack(model))
if __name__=='__main__':fit(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
