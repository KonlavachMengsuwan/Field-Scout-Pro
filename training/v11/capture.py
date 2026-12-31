from pathlib import Path
import time,os,sys,subprocess
os.chdir(Path(__file__).resolve().parent)
def run(key,split,n):
    t=time.time()
    path=Path('trained/'+key+'.onnx')
    while not path.is_file():time.sleep(3)
    time.sleep(2)
    print(time.ctime(),key,split,flush=True)
    with open('probe-'+key+'-'+split+'.log','wb') as log:
        subprocess.run(['node','probe.cjs',key,split,str(n)],stdout=log,stderr=subprocess.STDOUT,check=True)
    print(time.ctime(),key,'finished in',round(time.time()-t),flush=True)
if __name__=='__main__':
    phase=sys.argv[1]
    for key in sys.argv[3:]:run(key,phase,sys.argv[2])
