"""Learn the visible mask of one plant given a rough box around it."""
import sys, csv, time, math
from pathlib import Path
import cv2,numpy as np,torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import Network
from export import pack

def examples(field):
    axis=np.arange(128,dtype=np.float32)-63.5
    x,y=np.meshgrid(axis,axis)
    for raw in np.load(field/'train.npy',mmap_mode='r'):
        ids=raw[...,4]
        rgb=np.ascontiguousarray(raw[...,:3])
        for i in np.flatnonzero(np.bincount(ids.ravel(),minlength=256)>=64):
            if i in (0,255):continue
            u,v=np.where(ids==i)
            a,b=np.ptp(v)+1,np.ptp(u)+1
            span=max(a,b)
            sx=(x*(span/72.)+.5*(v.max()+v.min())).astype('f')
            sy=(y*(span/72.)+.5*(u.max()+u.min())).astype('f')
            col=cv2.remap(rgb,sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            obj=cv2.remap(ids,sx,sy,cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE)
            target=(obj==i)
            border=cv2.morphologyEx(target.astype('B'),cv2.MORPH_GRADIENT,np.ones((3,3),'B'))
            label=raw[u[0],v[0],3]
            assert label in (1,2)
            yield np.dstack((col,target*label,(obj!=0)&~target,border,obj!=255)).astype('B'),[72*a/span,72*b/span]

def augment(data,sizes,idx):
    batch=len(idx)
    # Jitter each side by up to 12% of the respective box dimension.
    d=sizes[idx]
    errors=(torch.rand(batch,4,device='cuda')-.5)*.24
    lo=d*(errors[:,:2]-.5)
    hi=d*(errors[:,2:]+.5)
    mid=(hi+lo)/2
    rate=(hi-lo).amax(1)/72
    axis=torch.arange(96,device='cuda')-47.5
    u=mid[:,0,None,None]+rate[:,None,None]*axis[None,None,:]
    v=mid[:,1,None,None]+rate[:,None,None]*axis[None,:,None]
    inside=((u>=lo[:,0,None,None])&(u<hi[:,0,None,None])&
            (v>=lo[:,1,None,None])&(v<hi[:,1,None,None]))
    grid=torch.stack(torch.broadcast_tensors(u,v),dim=-1)/63.5
    src=data[idx].permute(0,3,1,2).float()
    t=F.grid_sample(src,grid,mode='nearest',align_corners=True,padding_mode='border')
    rgb=F.grid_sample(src[:,:3],grid,align_corners=True,padding_mode='border')/255
    def rand(c=1):return torch.rand((batch,c,1,1),device='cuda')*2-1
    rgb=rgb.clamp(0,1).pow(1+.26*rand())*(1+.18*rand())*(1+.045*rand(3))+.026*rand()
    rgb=(rgb+.009*torch.randn_like(rgb)).clamp(0,1)
    rgb[:,2]=(rgb[:,2]*127+128*inside.float())/255
    z=torch.cat((rgb,t[:,3:]),dim=1)
    if np.random.rand()<.5:z=z.transpose(2,3)
    if np.random.rand()<.5:z=z.flip(2)
    if np.random.rand()<.5:z=z.flip(3)
    return ((z[:,:3]-.4)*4).contiguous(memory_format=torch.channels_last),z[:,3:]

def objective(pred,t):
    cls,neighbor,edge,valid=t.unbind(1)
    mask=(cls>0).float()
    def avg(value,wt):return ((value*wt).sum((1,2))/wt.sum((1,2)).clamp_min(1)).mean()
    ce=F.cross_entropy(pred[:,:3],cls.long(),reduction='none')
    semantic=avg(ce,(1+3*mask+2*neighbor)*valid)
    def bce(i,y,weight):
        return avg(F.binary_cross_entropy_with_logits(pred[:,i],y,reduction='none'),valid*weight)
    fg=pred[:,:3].softmax(1)[:,1:].sum(1)*valid
    dice=1-((2*(fg*mask).sum((1,2))+1)/((fg+mask).sum((1,2))+1)).mean()
    return torch.stack([semantic,dice,.16*bce(3,neighbor,1+3*neighbor),.13*bce(6,edge,1+5*edge)])

def train(field,checkpoint,folder):
    folder.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(9305)
    np.random.seed(9305)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=True
    samples,dims=zip(*examples(field))
    data=torch.tensor(np.stack(samples),device='cuda')
    sizes=torch.tensor(dims,device='cuda',dtype=torch.float32)
    del samples
    model=Network()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    model.to('cuda',memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.005,fused=True)
    bs,epochs=32,24
    steps=math.ceil(len(data)/bs)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0017,total_steps=epochs*steps,pct_start=.1,cycle_momentum=False)
    scale=torch.amp.GradScaler('cuda',init_scale=512.)
    start=time.time()
    print('Box',len(data),steps*epochs)
    with (folder/'loss.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['epoch','steps','loss','class','dice','neighbors','edge'])
        for epoch in range(1,epochs+1):
            values=[]
            for ids in torch.randperm(len(data),device='cuda').split(bs):
                inp,t=augment(data,sizes,ids)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):out=model(inp)
                terms=objective(out.float(),t)
                scale.scale(terms.sum()).backward()
                scale.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
                scale.step(opt)
                scale.update()
                sch.step()
                values.append(terms.detach())
            row=torch.stack(values).mean(0).cpu().numpy()
            assert np.isfinite(row).all()
            writer.writerow([epoch,steps,*[round(float(x),7) for x in [row.sum(),*row]]])
            f.flush()
            print(epoch,row.round(4),round(time.time()-start,1),flush=True)
    torch.save(model.state_dict(),folder/'model.pt')
    (folder/'box.f16').write_bytes(pack(model))

if __name__=='__main__':train(*map(Path,sys.argv[1:4]))
