"""Rebuild, validate or test the two additions to Field Scout Pro."""
import os,sys,subprocess,argparse
from pathlib import Path
D=Path(__file__).resolve().parent
W=D.parent
M=W/'multi'
def run(p,*args):
    print(p.relative_to(W),*args,flush=True)
    subprocess.run(['node' if p.suffix=='.cjs' else sys.executable,str(p),*args],check=True,cwd=W.parent)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only',choices=['prepare','stage','all','train','calibrate','test','qa','build'],default='all')
    parser.add_argument('--jobs',type=int,default=5)
    opts=parser.parse_args()
    if not 1<=opts.jobs<=16:parser.error('Use between 1 and 16 jobs')
    jobs=str(opts.jobs)
    os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONUTF8='1',VAL_JOBS=jobs)
    if opts.only in ('prepare','stage','all'):
        run(M/'train_multi.py','--only','prepare')
        run(W/'cropcount/fetch.py')
        run(M/'get_more.py')
        run(M/'guard.py')
        run(M/'extra/unseen/prepare.py')
        run(D/'potatoes/restore.py','--audit')
        if opts.only=='prepare':return
        run(D/'stage_tiny.py')
        run(D/'stage_potato.py')
        if opts.only=='stage':return
    if opts.only in ('train','all'):
        run(D/'train.py','tiny')
        run(D/'train.py','potato')
    if opts.only in ('calibrate','train','all'):
        run(M/'build.py')
        run(D/'val.cjs','base',jobs)
        for key in ('tiny','potato'):run(D/'run_val.py',key)
        run(D/'lock.py')
        print('The fresh app is ready. Test it separately with --only test.')
    elif opts.only=='build':
        run(M/'build.py')
        run(D/'report.py')
        run(D/'build.py')
    elif opts.only=='test':
        run(M/'build.py')
        if not (W.parent/'outputs/Field-Scout-Pro-Detail-Edition.html').is_file():run(D/'build.py','--fresh')
        for mode in ('multi','detail'):run(D/'eval/scan.cjs','--mode',mode,'--jobs',jobs)
        run(D/'eval/score.py')
        run(D/'eval/coordinates.py')
        run(D/'report.py')
        run(D/'build.py')
    elif opts.only=='qa':
        run(D/'qa/unit.cjs')
        run(D/'qa/run.cjs','--full')
if __name__=='__main__':main()
