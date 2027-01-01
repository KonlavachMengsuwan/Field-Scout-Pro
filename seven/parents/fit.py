"""Fine-tune the WeedsGalore parent model with wider views and contact supervision."""
import csv,math,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import Network,sample,loss_fn
from association.fit import penalty,features
from export import pack

def window(bank,ids,side):
    n=len(ids)
    def rand():return torch.rand((n,1,1),device=bank.device)
    axis=torch.arange(side,device=bank.device).float()-(side-1)/2
    x,y=axis[None,None,:],axis[None,:,None]
    angle=rand()*(2*math.pi)
    c,s=angle.cos(),angle.sin()
    flip=torch.sign(.5-rand())
    k=.80+.50*rand()
    margin=(side-1)/2*k*(c.abs()+s.abs())
    assert side<=320
    a=margin+(599.-2*margin)*rand()
    b=margin+(599.-2*margin)*rand()
    xx=(k*(flip*c*x-s*y)+a).clamp(0,599)
    yy=(k*(flip*s*x+c*y)+b).clamp(0,599)
    i,j=xx.round().long(),yy.round().long()
    t=bank[ids[:,None,None],j,i].float()
    # Pixel centers, labels and vector targets stay in the same frame.
    u=(t[...,5]+i-xx)/k
    v=(t[...,6]+j-yy)/k
    t[...,5]=flip*(c*u+s*v)
    t[...,6]=-s*u+c*v
    grid=torch.stack((xx,yy),-1)/299.5-1
    src=bank[ids,:,:,:3].float().permute(0,3,1,2)
    rgb=F.grid_sample(src,grid,align_corners=True)/255
    rgb=rgb.clamp(0,1).pow(.72+.56*rand()[:,None])*(.80+.40*rand()[:,None])
    rgb=rgb*(.95+.10*torch.rand((n,3,1,1),device=bank.device))+.05*rand()[:,None]-.025
    rgb+=torch.randn_like(rgb)*.008
    return ((rgb.clamp(0,1)-.4)*4).contiguous(memory_format=torch.channels_last),t

def joint(logits,t):
    # A contact pixel is close to two reference instances. Withhold
    # foreground/background supervision here for ambiguous ID 255.
    ids=t[...,10].long()
    valid=t[...,8]
    near=t[...,9]*valid
    cls=F.cross_entropy(logits[:,:3],t[...,3].long(),ignore_index=255,reduction='none')
    count=torch.zeros(len(ids),256,device=ids.device)
    count.scatter_add_(1,ids.flatten(1),valid.flatten(1))
    # Downweight large plants by the square root of their visible pixel count.
    freq=count.gather(1,ids.flatten(1)).reshape_as(near).clamp_min(64.)
    dv=F.smooth_l1_loss(logits[:,4:6].permute(0,2,3,1),t[...,5:7]/64.,reduction='none',beta=.06).sum(-1)
    w=valid*(1+5*near)*freq.rsqrt()
    return .28*(cls*near).sum()/near.sum().clamp_min(1)+.85*(w*dv).sum()/w.sum().clamp_min(1)

def fit(field,checkpoint,folder,mode):
    assert mode in ('context','contact')
    seed=10832
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=True
    bank=features(field)
    assert len(bank)==104
    net=Network()
    net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    net.to('cuda',memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.00088,weight_decay=.005,fused=True)
    bs,epochs,side=16,96,320
    steps=math.ceil(len(bank)/bs)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.00088,total_steps=epochs*steps,pct_start=.1,cycle_momentum=False)
    scaler=torch.amp.GradScaler('cuda',init_scale=512.)
    w=torch.tensor([.45,1.,1.35],device='cuda')
    start=time.time()
    out=folder/mode
    out.mkdir(exist_ok=True,parents=True)
    with (out/'loss.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['epoch','steps','loss','ce','dice','center','flow','edge','vote','pair','contact'])
        for epoch in range(1,epochs+1):
            values=[]
            for j,ids in enumerate(torch.randperm(len(bank),device='cuda').split(bs)):
                x,t=sample(bank,ids,side) if j%3==0 else window(bank,ids,side)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):outmap=net(x)
                scores=outmap.float()
                basic=loss_fn(scores,t,w)
                d,p=penalty(scores,t,'B')
                extra=joint(scores,t) if mode=='contact' else d.new_zeros(())
                terms=torch.cat([basic,torch.stack([1.10*d,.50*p,extra])])
                scaler.scale(terms.sum()).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
                scaler.step(opt)
                scaler.update()
                sch.step()
                values.append(terms.detach())
            row=torch.stack(values).mean(0).cpu().numpy()
            assert np.isfinite(row).all()
            writer.writerow([epoch,steps,*[round(float(x),7) for x in [row.sum(),*row]]])
            f.flush()
            if epoch%16==0 or epoch==1:
                print(mode,epoch,round(float(row.sum()),6),round(time.time()-start,1),flush=True)
    torch.save(net.state_dict(),out/'model.pt')
    (out/'parent.f16').write_bytes(pack(net))

if __name__=='__main__':fit(*map(Path,sys.argv[1:4]),sys.argv[4])
