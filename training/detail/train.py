"""Train the native-detail weed detector and the potato specialist from existing YOLO weights."""
from pathlib import Path
import os,json,time,sys,shutil,gc,csv
P=Path(__file__).resolve().parent
W=P.parent
for k,v in dict(YOLO_CONFIG_DIR=P/'settings',MPLCONFIGDIR=P/'mpl',TMP=P/'tmp',TEMP=P/'tmp',TORCH_HOME=P/'torch',YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false', WANDB_DISABLED='true',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',PYTHONUTF8='1').items():
    os.environ[k]=str(v)
for name in ['settings','tmp','torch','mpl','trained']:(P/name).mkdir(exist_ok=True)
os.chdir(P)
def main(task):
    import torch,torchvision,ultralytics
    from ultralytics import YOLO,settings
    settings.update(dict(sync=False,wandb=False,mlflow=False,tensorboard=False,comet=False,clearml=False,hub=False))
    print(torch.__version__,ultralytics.__version__,torch.cuda.get_device_name(0),flush=True)
    if not (P/'yolo11n.pt').exists():shutil.copyfile(W/'distance/yolo11n.pt',P/'yolo11n.pt')
    assert task in ('tiny','potato')
    tiny=task=='tiny'
    model=YOLO(str(W/('distance/trained/distance.pt' if tiny else 'multi/trained/multi.pt')))
    model.train(data=str(P/task/'data.yaml'),imgsz=608 if tiny else 768,epochs=17 if tiny else 19,batch=18 if tiny else 13,
        device=0,workers=2,cache='ram',amp=True,project=str(P/'runs'),name=task,patience=17,
        seed=993 if tiny else 865,deterministic=False,optimizer='AdamW',lr0=.00065 if tiny else .00045,lrf=.08,cos_lr=True,warmup_epochs=1,warmup_bias_lr=.001,
        mosaic=.14,close_mosaic=0,fliplr=.5,flipud=.5,degrees=19,scale=.28,
        hsv_h=.016,hsv_s=.42,hsv_v=.30,mask_ratio=4,overlap_mask=False,plots=False,save=True,verbose=False)
    run=Path(model.trainer.best).parent.parent
    target=P/'trained'/(task+'.pt')
    shutil.copyfile(model.trainer.best if tiny else model.trainer.last,target)
    shutil.copyfile(run/'results.csv',P/'trained'/(task+'.csv'))
    print('Selected',run,flush=True)
    del model
    gc.collect();torch.cuda.empty_cache()
    YOLO(str(target)).export(format='onnx',opset=17,imgsz=672 if tiny else 1024,device='cpu',simplify=False,dynamic=False,nms=False)
    print('Finished export',task,flush=True)
if __name__=='__main__':main(sys.argv[1])
