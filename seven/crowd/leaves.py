"""Fine-tune Focus with extra crowded cases using clean or mixed support."""
import sys, csv, time, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import Network
from export import pack

def augment(bank,ids,mixed):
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
    noisy=(torch.rand(n,device=bank.device)<(.52 if mixed else 0)).long()
    src=bank[ids,noisy]
    rgb=F.grid_sample(src[:,:3],grid,align_corners=True)/255
    m,leaf,known=F.grid_sample(src[:,3:],grid,mode='nearest',align_corners=True).unbind(1)
    # Cut a patch out of the support to simulate lost tips.
    noise=F.interpolate(torch.randn(n,1,6,6,device=bank.device),size=side,mode='bilinear',align_corners=False)[:,0]
    keep=(noise>-.97)|(rand()>.25)
    m=m*keep;leaf=leaf*keep;known=known*keep
    gamma=.76+.48*rand()
    rgb=rgb.clamp(0,1).pow(gamma[:,None])*(.83+.34*rand()[:,None])
    rgb=rgb*(.95+.10*torch.rand((n,3,1,1),device=bank.device))+.05*rand()[:,None]-.025
    rgb=rgb+torch.randn_like(rgb)*.009
    rgb=torch.where(m[:,None]>0,rgb,16./255.)
    inp=((rgb.clamp(0,1)-.4)*4).contiguous(memory_format=torch.channels_last)
    return inp,leaf.long(),known

from detail.fit import targets, objective

def fit(root,checkpoint,kind):
    assert kind in ('clean','mixed')
    seed=9377
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=True
    np.random.seed(seed)
    bank=torch.tensor(np.load(root/'crops.npy'),device='cuda',dtype=torch.float32).permute(0,1,4,2,3)
    net=Network()
    net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    net.to('cuda',memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.00085,weight_decay=.005,fused=True)
    bs,epochs=20,100
    steps=math.ceil(len(bank)/bs)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.00085,total_steps=epochs*steps,pct_start=.1,cycle_momentum=False)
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
                inp,labels,plant=augment(bank,ids,kind=='mixed')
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
