"""Plant-conditioned leaf models. Fine-tune only the project's open leaf model D."""
import sys, csv, time, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import Network
from export import pack

def augment(bank,ids,cross):
    n=len(ids)
    side=96
    def rand():return torch.rand((n,1,1),device=bank.device)
    axis=torch.arange(side,device=bank.device).float()-47.5
    x,y=axis[None,None,:],axis[None,:,None]
    theta=rand()*(2*math.pi)
    c,s=theta.cos(),theta.sin()
    k=104./(66.+19.*rand())
    u=(k*torch.sign(.5-rand())*(c*x-s*y)+rand()*6-3)/63.5
    v=(k*(s*x+c*y)+rand()*6-3)/63.5
    grid=torch.stack((u,v),dim=-1)
    src=bank[ids]
    rgb=F.grid_sample(src[:,:3],grid,align_corners=True)/255
    m,leaf=F.grid_sample(src[:,3:],grid,mode='nearest',align_corners=True).unbind(1)
    if cross:
        # Pick an occupied donor blade by a random foreground pixel.
        r=torch.rand_like(leaf)*(leaf>0)
        donor=leaf.roll(1,0)
        key=donor.flatten(1).gather(1,r.roll(1,0).flatten(1).argmax(1,keepdim=True))
        patch=(donor==key[:,:,None])&(donor>0)&(rand()<.52)
        rgb=torch.where(patch[:,None],rgb.roll(1,0),rgb)
        m=torch.where(patch,1.,m)
        leaf=torch.where(patch,16.,leaf)
        # Simulate the weak image detail of small plants.
        scale=int(np.random.choice([16,24,32,48]))
        low=F.interpolate(F.interpolate(rgb,size=scale,mode='area'),size=side,mode='bilinear',align_corners=False)
        rgb=torch.where((rand()<.42)[:,None],low,rgb)
    gamma=.76+.48*rand()
    rgb=rgb.clamp(0,1).pow(gamma[:,None])*(.83+.34*rand()[:,None])
    rgb=rgb*(.95+.10*torch.rand((n,3,1,1),device=bank.device))+.05*rand()[:,None]-.025
    rgb=rgb+torch.randn_like(rgb)*.009
    rgb=torch.where(m[:,None]>0,rgb,16./255.)
    inp=((rgb.clamp(0,1)-.4)*4).contiguous(memory_format=torch.channels_last)
    return inp,leaf.long(),m

def targets(ids,m):
    n,h,w=ids.shape
    a=torch.arange(h,device=ids.device,dtype=torch.float)
    x,y=a.view(1,1,w),a.view(1,h,1)
    idx=ids.flatten(1)
    def sums(arr):
        return torch.zeros(n,17,device=ids.device).scatter_add_(1,idx,arr.expand(n,h,w).flatten(1))
    count=sums(torch.ones_like(x))
    cx=sums(x)/count.clamp_min(1)
    cy=sums(y)/count.clamp_min(1)
    def get(vals):return vals.gather(1,idx).view_as(ids)
    keep=(ids>0)&(get(count)>=12)
    dx,dy=get(cx)-x,get(cy)-y
    radius=(.17*count[:,1:].sqrt()).clamp(2.2,5.2)
    d2=(x[:,None]-cx[:,1:,None,None]).square()+(y[:,None]-cy[:,1:,None,None]).square()
    heat=((-d2/(2*radius[:,:,None,None].square())).exp()*(count[:,1:,None,None]>=12)).amax(1)
    fg=keep.float()
    u=torch.where(keep,ids,0).float()
    hi=F.max_pool2d(u,3,1,1)
    lo=-F.max_pool2d(-torch.where(keep,u,20.),3,1,1)
    seam=((hi>lo)&keep).float()
    return fg,heat,dx,dy,seam,get(count).clamp_min(16).rsqrt(),m

def objective(out,truth):
    mask,heat,dx,dy,seam,balance,plant=truth
    def avg(err,weight):
        return ((err*weight).sum((1,2))/weight.sum((1,2)).clamp_min(1)).mean()
    blade=out[:,1:3].logsumexp(1)-out[:,0]
    fg=F.binary_cross_entropy_with_logits(blade,mask,reduction='none')
    # Untraced tissue of a labeled plant has no foreground loss.
    obj=avg(fg,mask+(1-plant)*.10)
    flow=0
    for j,d in [(4,dx),(5,dy)]:
        flow+=avg(F.smooth_l1_loss(out[:,j],d/32,reduction='none',beta=.1),mask*balance*16)
    err=(out[:,3].sigmoid()-heat).square()
    center=avg(err,1.+plant*2)+avg(err,heat)
    edge=avg(F.binary_cross_entropy_with_logits(out[:,6],seam,reduction='none'),mask*(1+6*seam))
    return torch.stack([.12*obj,1.8*center,1.2*flow,.16*edge])

def fit(root,checkpoint,kind):
    assert kind in ('focus','cross')
    seed=9162
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=True
    np.random.seed(seed)
    bank=torch.tensor(np.load(root/'crops.npy'),device='cuda',dtype=torch.float32).permute(0,3,1,2)
    net=Network()
    net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    with torch.no_grad():
        net.head.weight[4:6]*=2
        net.head.bias[4:6]*=2
    net.to('cuda',memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.0019,weight_decay=.005,fused=True)
    bs,epochs=20,144
    steps=math.ceil(len(bank)/bs)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0019,total_steps=epochs*steps,pct_start=.1,cycle_momentum=False)
    scale=torch.amp.GradScaler('cuda',init_scale=512.)
    folder=root/kind
    folder.mkdir(exist_ok=True,parents=True)
    start=time.time()
    print(kind,len(bank),steps*epochs)
    with (folder/'loss.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['epoch','steps','loss','foreground','centers','displacement','seams'])
        for epoch in range(1,epochs+1):
            values=[]
            for ids in torch.randperm(len(bank),device='cuda').split(bs):
                inp,labels,plant=augment(bank,ids,kind=='cross')
                truth=targets(labels,plant)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    preds=net(inp)
                terms=objective(preds.float(),truth)
                scale.scale(terms.sum()).backward()
                scale.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
                scale.step(opt)
                scale.update()
                sch.step()
                values.append(terms.detach())
            row=torch.stack(values).mean(0).cpu().numpy()
            assert np.isfinite(row).all()
            writer.writerow([epoch,steps,*[round(float(x),7) for x in [row.sum(),*row]]])
            f.flush()
            if epoch%12==0 or epoch==1:
                print(kind,epoch,round(float(row.sum()),4),row.round(4),round(time.time()-start,1),flush=True)
    torch.save(net.state_dict(),folder/'model.pt')
    (folder/'leaf.f16').write_bytes(pack(net))

if __name__=='__main__':fit(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
