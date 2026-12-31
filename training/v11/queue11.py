from pathlib import Path
import time,os,sys,subprocess
os.chdir(Path(__file__).resolve().parent)
def run(key,argv):
    print(time.ctime(),key,flush=True)
    with open('fit-'+key+'.log','wb') as log:
        subprocess.run([sys.executable,'-u',*argv],stdout=log,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':
    for key in sys.argv[1:]:
        if key.startswith('wait-'):
            while not Path('trained/'+key[5:]+'.onnx').is_file():time.sleep(3)
            time.sleep(4)
        elif key=='mine':run(key,['mine.py'])
        elif key=='E':run(key,['verify/train_verifier.py'])
        else:run(key,['fit.py',key])
    print(time.ctime(),'finished',flush=True)
