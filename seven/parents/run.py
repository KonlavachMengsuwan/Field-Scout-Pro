"""Run independent field model comparisons, using only the locked pairs on test."""
import concurrent.futures,json,subprocess,sys
from pathlib import Path
from itertools import product
HERE=Path(__file__).resolve().parent
def run(split,field,crowd,root,workers=3,*requested):
    if split=='val':
        jobs=list(product(('B','context','B-context','contact','B-contact'),('repair','recovery')))
    elif split=='test':
        configs=json.loads((Path(root)/'selection.json').read_text('utf8'))['configs']
        jobs=sorted({(c['source'],c['fix']) for c in configs.values()})
    else:raise ValueError('Specify val or test')
    if requested:jobs=[j for j in jobs if '_'.join(j) in requested]
    assert jobs
    def score(job):
        subprocess.run(['node',str(HERE/'evaluate.cjs'),split,field,crowd,root,*job],check=True)
    with concurrent.futures.ThreadPoolExecutor(int(workers)) as pool:
        list(pool.map(score,jobs))
if __name__=='__main__':run(*sys.argv[1:])
