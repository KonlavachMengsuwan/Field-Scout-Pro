"""Scale adaptation of the project's own field leaf network.

Only outlined examples supervise blade centers, displacements and contours.
The extra plant-only examples are a weak cue about likely leaf foreground.
"""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import csv, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import Network,sample,loss_fn
from export import pack

def reduced(t):
    # Tile four half-size views. Sample at existing label positions and
    # antialias RGB. Centroid displacement is in units of pixels.
    n=t.shape[0]
    half=t[:,::2,::2].contiguous()
    half[...,:3]=F.avg_pool2d(t[...,:3].permute(0,3,1,2),2).permute(0,2,3,1)
    half[...,5:7]*=.5
    return half.view(n//4,2,2,176,176,9).permute(0,1,3,2,4,5).reshape(n//4,352,352,9)

def fit(field,blade,out):
    out.mkdir(exist_ok=True,parents=True)
    seed=8731
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=True
    bank=torch.from_numpy(np.load(blade/'targets.npy')).cuda()
    weak=torch.from_numpy(np.load(field/'targets.npy')).cuda()
    net=Network().to('cuda',memory_format=torch.channels_last)
    net.load_state_dict(torch.load(blade/'model.pt',map_location='cpu',weights_only=True))
    opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.005,fused=True)
    steps,epochs=25,20
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.00065,total_steps=epochs*steps,pct_start=.1,cycle_momentum=False)
    scale=torch.amp.GradScaler('cuda',init_scale=512.)
    w=torch.tensor([.55,1.,1.1],device='cuda')
    with (out/'loss.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['epoch','steps','loss','ce','dice','center','flow','edge','foreground'])
        for epoch in range(1,epochs+1):
            net.train()
            records=[]
            for _ in range(steps):
                pieces=bank[torch.randint(len(bank),(24,),device='cuda')]
                mixed=torch.cat([pieces[:8],reduced(pieces[8:])])
                x,t=sample(mixed,torch.arange(12,device='cuda'),320)
                z,g=sample(weak,torch.randint(len(weak),(4,),device='cuda'),320)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    preds=net(torch.cat([x,z])).float()
                base=loss_fn(preds[:12],t,w)
                fg=preds[12:,1:3].logsumexp(1)-preds[12:,0]
                mask=(g[...,3]>0).float()
                pixel=F.binary_cross_entropy_with_logits(fg,mask,reduction='none')
                aux=(pixel*(1+4*mask)).mean()
                loss=torch.cat([base,(.55*aux).view(1)])
                scale.scale(loss.sum()).backward()
                scale.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
                scale.step(opt)
                scale.update()
                sched.step()
                records.append(loss.detach())
            values=torch.stack(records).mean(0).cpu().numpy()
            assert np.isfinite(values).all()
            writer.writerow([epoch,steps,*[round(float(x),7) for x in [values.sum(),*values]]])
            f.flush()
            print(epoch,values.round(4),flush=True)
    torch.save(net.state_dict(),out/'model.pt')
    (out/'leaves.f16').write_bytes(pack(net))

if __name__=='__main__':fit(*map(Path,sys.argv[1:4]))
