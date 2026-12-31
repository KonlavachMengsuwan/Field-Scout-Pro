"""Matched training budgets for the field-only control and PS-Plant transfer.
Run after preparing paired WeedsGalore crops and the November PS-Plant frames.
"""
from pathlib import Path
import csv,sys,time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import Network
from export import pack
from crowd.leaves import augment

def targets(ids,m):
    n,h,w=ids.shape
    a=torch.arange(h,device=ids.device,dtype=torch.float)
    x,y=a.view(1,1,w),a.view(1,h,1)
    idx=ids.flatten(1)
    def sums(arr):
        return torch.zeros(n,21,device=ids.device).scatter_add_(1,idx,arr.expand(n,h,w).flatten(1))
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
    lo=-F.max_pool2d(-torch.where(keep,u,24.),3,1,1)
    seam=((hi>lo)&keep).float()
    return fg,heat,dx,dy,seam,get(count).clamp_min(16).rsqrt(),m

def objective(out,truth,edge):
    mask,heat,dx,dy,seam,balance,plant=truth
    def avg(err,weight):
        return ((err*weight).sum((1,2))/weight.sum((1,2)).clamp_min(1)).mean()
    blade=out[:,1:3].logsumexp(1)-out[:,0]
    fg=F.binary_cross_entropy_with_logits(blade,mask,reduction='none')
    # Untraced tissue of a labeled plant has no foreground loss.
    obj=avg(fg,mask+(1-plant)*.10)
    flow=0
    weight=mask*balance*16
    if edge:weight=weight*(1+3*seam)
    for j,d in [(4,dx),(5,dy)]:
        flow+=avg(F.smooth_l1_loss(out[:,j],d/32,reduction='none',beta=.1),weight)
    err=(out[:,3].sigmoid()-heat).square()
    center=avg(err,1.+plant*2)+avg(err,heat)
    border=avg(F.binary_cross_entropy_with_logits(out[:,6],seam,reduction='none'),mask*(1+6*seam))
    return torch.stack([.12*obj,1.8*center,1.2*flow,(.38 if edge else .16)*border])


def train(crops,root,checkpoint,name):
    assert name in ('control','transfer','boundary','layered')
    seed=9721
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=True
    bank=np.load(crops)
    assert bank.shape==(221,2,128,128,6)
    if name!='control':
        ext=np.load(root/'november.npy')
        assert ext.shape==(143,128,128,5)
        ext=np.concatenate([ext,ext[...,3:4]],axis=-1)
        bank=np.concatenate([bank,np.stack([ext,ext],axis=1)])
    assert bank[:221,...,4].max()<20 and bank[...,4].max()<=20
    bank=torch.tensor(bank,dtype=torch.float32,device='cuda').permute(0,1,4,2,3)
    net=Network()
    net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    net.to('cuda',memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.005,fused=True)
    epochs,steps=80,15
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.00065,total_steps=epochs*steps,pct_start=.1,cycle_momentum=False)
    scale=torch.amp.GradScaler('cuda',init_scale=512.)
    folder=root/name
    folder.mkdir(exist_ok=True,parents=True)
    start=time.time()
    with (folder/'loss.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['epoch','steps','loss','foreground','centers','displacement','seams'])
        for epoch in range(1,epochs+1):
            values=[]
            order=torch.randperm(221,device='cuda')
            core=torch.cat([order,order[:4]]).view(steps,15)
            # Five replacement draws. In the control the source is the field bank.
            lo,hi=(0,221) if name=='control' else (221,364)
            supplement=torch.randint(lo,hi,(steps,5),device='cuda')
            for ids in torch.cat([core,supplement],1):
                inp,labels,plant=augment(bank,ids,True)
                if name=='layered':
                    # Use a PS-Plant blade to obscure a field plant in the
                    # same normalized crop. Keep the donor as a new instance.
                    # Never rewrite the PS-Plant targets used for direct supervision.
                    donor=labels[15:].repeat(3,1,1)
                    rgb=inp[15:].repeat(3,1,1,1)
                    r=torch.rand_like(donor,dtype=torch.float32)*(donor>0)
                    pick=r.flatten(1).argmax(1,keepdim=True)
                    blade=donor.flatten(1).gather(1,pick)
                    m=(donor==blade[:,:,None])&(donor>0)
                    place=(m&(labels[:15]>0)).sum((1,2),keepdim=True)>=12
                    m=m&place&(torch.rand((15,1,1),device='cuda')<.55)
                    inp[:15]=torch.where(m[:,None],rgb,inp[:15])
                    labels[:15]=torch.where(m,20,labels[:15])
                    plant[:15]=torch.where(m,1.,plant[:15])
                truth=targets(labels,plant)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    preds=net(inp)
                terms=objective(preds.float(),truth,name in ('boundary','layered'))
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
            if epoch%20==0 or epoch==1:
                print(name,epoch,round(float(row.sum()),5),round(time.time()-start,1),flush=True)
    torch.save(net.state_dict(),folder/'model.pt')
    (folder/'leaf.f16').write_bytes(pack(net))

if __name__=='__main__':train(*map(Path,sys.argv[1:4]),sys.argv[4])
