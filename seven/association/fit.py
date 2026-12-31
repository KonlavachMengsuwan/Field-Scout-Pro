"""Learn per-pixel votes for a parent plant using only WeedsGalore training IDs.

Run this after seven/prepare.py and the original field training in seven/README.md.
A and B start from the same project-trained field weights. C starts from noise.
"""
import csv, sys, time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import Network, sample, loss_fn
from export import pack

def features(root):
    # A plant ID is meaningful only within one photograph. Mark plant pixels
    # within 5 px (Chebyshev distance) of another ID, ignoring void and soil.
    img=np.load(root/'train.npy',mmap_mode='r')
    base=np.load(root/'targets.npy',mmap_mode='r')
    t=np.zeros((*base.shape[:3],11),np.float16)
    t[...,:9]=base
    for dst,source in zip(t,img):
        ids=source[...,4].copy()
        ids[ids==255]=0
        low=ids.copy()
        low[low==0]=255
        kernel=np.ones((11,11),np.uint8)
        border=((cv2.dilate(ids,kernel)>ids)|(cv2.erode(low,kernel)<ids))&(ids>0)
        dst[...,9]=border
        dst[...,10]=ids
    return torch.from_numpy(t).cuda()

def penalty(scores,t,mode):
    # Regress a displacement to the centroid. Keep the supervised vote of
    # two pixels consistent if they share an ID, and preserve the true
    # separation of two different plants when the two pixels are neighbors.
    v=scores[:,4:6].permute(0,2,3,1)
    target=t[...,5:7]/64.
    residual=v-target
    active=t[...,8]
    contact=t[...,9]
    mass=active+(3*contact if mode!='A' else 0)
    def weighted(diff,mask):
        err=F.smooth_l1_loss(diff,torch.zeros_like(diff),reduction='none',beta=.06)
        return (err.sum(-1)*mask).sum()/mask.sum().clamp_min(1)
    distance=weighted(residual,mass)
    if mode=='A':return distance,torch.zeros((),device=t.device)
    axis=int(np.random.randint(1,3))
    step=int(np.random.choice([4,8,16,32]))
    gap=residual-residual.roll(step,axis)
    labels=t[...,10]
    pair=active*active.roll(step,axis)
    if axis==1:pair[:,:step,:]=0
    else:pair[:,:,:step]=0
    pair=pair*(1+3*(labels!=labels.roll(step,axis)).float())
    return distance,weighted(gap,pair)

def fit(data,out,mode):
    assert mode in ('A','B','C')
    seed=1817 if mode!='C' else 1819
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=True
    bank=features(data)
    model=Network().to('cuda',memory_format=torch.channels_last)
    if mode!='C':
        model.load_state_dict(torch.load(data/'model.pt',map_location='cpu',weights_only=True))
    out.mkdir(exist_ok=True,parents=True)
    bs,side=16,320
    epochs=96 if mode!='C' else 224
    iters=(len(bank)+bs-1)//bs
    peak=.00095 if mode!='C' else .003
    opt=torch.optim.AdamW(model.parameters(),lr=peak,weight_decay=.005,fused=True)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=peak,total_steps=epochs*iters,
                                         pct_start=.1,cycle_momentum=False)
    scale=torch.amp.GradScaler('cuda',init_scale=512.)
    w=torch.tensor([.45,1.,1.35],device='cuda')
    start=time.time()
    print(mode,epochs,seed,len(bank),peak,flush=True)
    with (out/'loss.csv').open('w',newline='') as f:
        csvout=csv.writer(f,lineterminator='\n')
        csvout.writerow(['epoch','steps','loss','ce','dice','center','flow','edge','vote','pair','lr'])
        for epoch in range(1,epochs+1):
            model.train()
            records=[]
            for ids in torch.randperm(len(bank),device='cuda').split(bs):
                x,t=sample(bank,ids,side,True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    scores=model(x)
                scores=scores.float()
                basic=loss_fn(scores,t,w)
                d,p=penalty(scores,t,mode)
                losses=torch.cat((basic,torch.stack((1.10*d,.50*p))))
                scale.scale(losses.sum()).backward()
                scale.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
                scale.step(opt)
                scale.update()
                sch.step()
                records.append(losses.detach())
            vals=torch.stack(records).mean(0).cpu().numpy()
            assert np.isfinite(vals).all()
            csvout.writerow([epoch,iters,*[round(float(x),7) for x in [vals.sum(),*vals]],sch.get_last_lr()[0]])
            f.flush()
            if epoch%16==0 or epoch==1:
                print(mode,epoch,round(float(vals.sum()),5),round(time.time()-start,1),flush=True)
        torch.save(model.state_dict(),out/'model.pt')
        (out/'parent.f16').write_bytes(pack(model))

if __name__=='__main__':fit(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
