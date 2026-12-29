from pathlib import Path
import subprocess,sys,time,os
D=Path(__file__).resolve().parent
key=sys.argv[1]
if '--wait'in sys.argv:
    for _ in range(520):
        if (D/'trained'/(key+'.onnx')).exists()and 'Finished export '+key in (D/('fit_'+key+'.log')).read_text('utf-8',errors='ignore'):break
        time.sleep(2)
    else:raise ValueError('Check training log')
subprocess.run([sys.executable,str(D/'probe.py'),key],check=True)
subprocess.run(['node',str(D/'val.cjs'),key,os.environ.get('VAL_JOBS','8')],check=True)
