"""Recover missing blades and reject nearby intruders in a wider window."""
import csv,math,sys,time
from pathlib import Path
import cv2,numpy as np,torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import Network
from export import pack
from detail.boxfit import objective

def pairs(raw,proposals):
    truth=raw[...,4]
    # One target per proposal. Reject background proposals and tiny slivers.
    mat=np.bincount((256*proposals.astype('i')+truth).ravel(),
        minlength=(int(proposals.max())+1)*256).reshape(-1,256)
    area=mat.sum(1)
    sizes=mat.sum(0)
    for k in np.flatnonzero(area>=90):
        if not k:continue
        i=np.argmax(mat[k,1:255])+1
        hit=mat[k,i]
        if hit<.28*area[k] or hit<.15*sizes[i]:continue
        yield k,i

def examples(field,root):
    tiles=np.load(field/'train.npy',mmap_mode='r')
    allids=np.memmap(root/'proposals.u16',dtype='<u2',mode='r',shape=tiles.shape[:3])
    pos=np.arange(160,dtype=np.float32)-79.5
    x,y=np.meshgrid(pos,pos)
    for raw,ids in zip(tiles,allids):
        rgb=np.ascontiguousarray(raw[...,:3])
        gt=np.ascontiguousarray(raw[...,4])
        for k,i in pairs(raw,ids):
            u,v=np.where(ids==k)
            a,b=np.ptp(v)+1,np.ptp(u)+1
            zoom=max(a,b)/64
            sx=(x*zoom+.5*(v.max()+v.min())).astype('f')
            sy=(y*zoom+.5*(u.max()+u.min())).astype('f')
            col=cv2.remap(rgb,sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            def project(array):
                return cv2.remap(array,sx,sy,cv2.INTER_NEAREST)
            actual=project(gt)
            target=actual==i
            initial=project(ids)==k
            neighbor=(actual!=0)&~target
            label=raw[...,3][gt==i][0]
            assert label in (1,2)
            edge=cv2.morphologyEx(target.astype('B'),cv2.MORPH_GRADIENT,np.ones((3,3),'B'))
            valid=(actual!=255)&(sx>=-.5)&(sy>=-.5)&(sx<599.5)&(sy<599.5)
            yield np.dstack((col,initial,target*label,neighbor,edge,valid)).astype('B')

def augment(data,idx):
    n=len(idx)
    def rand(c=1):return torch.rand((n,c,1,1),device='cuda')*2-1
    a=torch.arange(128,device='cuda',dtype=torch.float32)-63.5
    x,y=a[None,None,:],a[None,:,None]
    theta=rand()[:,0]*math.pi
    c,s=theta.cos(),theta.sin()
    k=1+.14*rand()[:,0]
    u=k*(c*x-s*y)*torch.sign(rand()[:,0])+rand()[:,0]*4
    v=k*(s*x+c*y)+rand()[:,0]*4
    grid=torch.stack((u,v),dim=-1)/79.5
    src=data[idx].permute(0,3,1,2).float()
    t=F.grid_sample(src[:,3:],grid,mode='nearest',align_corners=True)
    rgb=F.grid_sample(src[:,:3],grid,align_corners=True,padding_mode='border')/255
    rgb=rgb.clamp(0,1).pow(1+.26*rand())*(1+.18*rand())*(1+.045*rand(3))+.026*rand()
    rgb=(rgb+.009*torch.randn_like(rgb)).clamp(0,1)
    # Corrupt only the prior. Simulate both borrowed and missing leaf fragments.
    prior=t[:,0:1]
    noise=F.interpolate(torch.randn(n,1,6,6,device='cuda'),size=128,mode='bilinear',align_corners=False)
    rough=(rand()<.25)
    prior=torch.where(rough&(noise>.65)&(t[:,2:3]>0),1.,prior)
    prior=torch.where(rough&(noise<-.85),0.,prior)
    prior=torch.where(rand()<-.45,F.max_pool2d(prior,5,1,2),prior)
    # Randomly cut off one side of the proposal or include tissue of
    # another plant on that side. The target still describes visible pixels.
    phi=rand()*math.pi
    side=(x*phi.cos()+y*phi.sin())>12+11*rand()
    choice=rand()
    prior=torch.where(side&(choice<-.50),0.,prior)
    prior=torch.where(side&(choice>.50)&(t[:,2:3]>0),1.,prior)
    rgb[:,2]=(rgb[:,2]*127+128*prior[:,0])/255
    return ((rgb-.4)*4).contiguous(memory_format=torch.channels_last),t[:,1:]

def train(field,root,checkpoint,workspace):
    out=workspace/'recovery'
    out.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(10855)
    np.random.seed(10855)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=True
    data=torch.tensor(np.stack(list(examples(field,root))),device='cuda')
    net=Network()
    net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    net.to('cuda',memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.00080,weight_decay=.005,fused=True)
    bs,epochs=24,10
    steps=math.ceil(len(data)/bs)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.00080,total_steps=epochs*steps,pct_start=.1,cycle_momentum=False)
    scaler=torch.amp.GradScaler('cuda',init_scale=512.)
    start=time.time()
    print('Recovery',len(data),steps,steps*epochs,flush=True)
    with (out/'loss.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['epoch','steps','loss','class','dice','neighbors','edge'])
        for epoch in range(1,epochs+1):
            values=[]
            for ids in torch.randperm(len(data),device='cuda').split(bs):
                inp,t=augment(data,ids)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):outmap=net(inp)
                terms=objective(outmap.float(),t)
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
            print(epoch,row.round(4),round(time.time()-start,1),flush=True)
    torch.save(net.state_dict(),out/'model.pt')
    (out/'mask.f16').write_bytes(pack(net))

if __name__=='__main__':train(*map(Path,sys.argv[1:5]))
