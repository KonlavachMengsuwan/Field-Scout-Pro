"""Wait for completed validation captures. Freeze all operating points before candidate test capture."""
from pathlib import Path
import sys,os,subprocess,time,json
P=Path(__file__).resolve().parent
os.chdir(P)
def info(*s):print(time.ctime(),*s,flush=True)
def run(*args):
    info('Running',*args)
    subprocess.run(args,check=True)
def wait(names,folder):
    targets=[Path(folder)/(name+'.gz')for name in names]
    while not all(p.is_file() for p in targets):time.sleep(5)
def main():
    val=[row['name']for row in json.loads(Path('base/val.json').read_text())]
    wait(val,'base/cache')
    if not Path('evidence/lock.json').exists():
        for key in ['control','A','B','C','D','E']:
            if key!='control':wait(val,'candidate/'+key)
            run('node','evaluation.cjs','tune',key)
        run('node','evaluation.cjs','lock')
    run(sys.executable,'-u','capture.py','test',str(int(os.getenv('FSP_WORKERS','8'))),'A','B','C','D','E')
    wait([row['name']for row in json.loads(Path('base/test.json').read_text())],'base/cache')
    run('node','evaluation.cjs','test')
    info('All locked comparisons complete')
if __name__=='__main__':main()
