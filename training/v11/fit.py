"""Field Scout Pro v1.1 detector training. Start in the working directory."""
import os,sys,shutil,gc,time,json
from pathlib import Path
P=Path(__file__).resolve().parent
W=P/'kit/work'
os.chdir(P)
for v in ('settings','tmp','mpl','torch','trained','logs'):(P/v).mkdir(exist_ok=True)
for k,v in dict(YOLO_CONFIG_DIR=P/'settings',MPLCONFIGDIR=P/'mpl',TMP=P/'tmp',TEMP=P/'tmp',TORCH_HOME=P/'torch',YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false', WANDB_DISABLED='true',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',PYTHONUTF8='1').items():os.environ[k]=str(v)
def fit(key):
    import torch,ultralytics
    from ultralytics import YOLO,settings
    settings.update(dict(sync=False,wandb=False,mlflow=False,tensorboard=False,comet=False,clearml=False,hub=False))
    if not Path('yolo11n.pt').exists():shutil.copyfile(W/'detail/yolo11n.pt','yolo11n.pt')
    assert key in ('A','B','C','D')
    data=P/'hard/dataset/data.yaml' if key=='D' else W/'detail/tiny/data.yaml'
    assert data.is_file(),data
    counts=json.loads((W/'detail/tiny-summary.json').read_text('utf8'))
    assert [counts[s]['windows'] for s in ('train','val')]==[2151,184]
    init={'A':W/'distance/trained/distance.pt','B':P/'yolo11s-seg.pt','C':P/'arch/p2-init.pt','D':P/'trained/C.pt'}[key]
    assert init.is_file(),init
    target=P/'trained'/(key+'.pt')
    if target.exists():raise FileExistsError(target)
    print(time.ctime(),key,torch.__version__,ultralytics.__version__,torch.cuda.get_device_name(0),init,flush=True)
    bs=int(os.environ.get('FSP_BATCH',dict(A=18,B=12,C=12,D=12)[key]))
    model=YOLO(str(init))
    model.train(data=str(data),imgsz=608,epochs=8 if key=='D' else 17,batch=bs,device=0,
        workers=2,cache='ram',amp=True,project=str(P/'runs'),name=key,patience=17,
        seed=993,deterministic=False,optimizer='AdamW',lr0={'A':.00065,'B':.00085,'C':.00065,'D':.00029}[key],lrf=.08,cos_lr=True,warmup_epochs=1,warmup_bias_lr=.001,
        mosaic=.14 if key!='D' else .05,close_mosaic=0,fliplr=.5,flipud=.5,degrees=19,scale=.28,
        hsv_h=.016,hsv_s=.42,hsv_v=.30,mask_ratio=4,overlap_mask=False,plots=False,save=True,verbose=False)
    run=Path(model.trainer.best).parent.parent
    shutil.copyfile(model.trainer.best,target)
    shutil.copyfile(run/'results.csv',P/'trained'/(key+'.csv'))
    shutil.copyfile(run/'args.yaml',P/'trained'/(key+'.yaml'))
    print('Selected',run,flush=True)
    del model
    gc.collect();torch.cuda.empty_cache()
    export(key)
def export(key):
    from ultralytics import YOLO
    target=P/'trained'/(key+'.pt')
    YOLO(str(target)).export(format='onnx',opset=17,imgsz=672,device='cpu',simplify=False,dynamic=False,nms=False)
    print('Finished export',key,time.ctime(),flush=True)
if __name__=='__main__':
    for key in sys.argv[1:]:
        if key.startswith('export'):export(key[-1])
        else:fit(key)
