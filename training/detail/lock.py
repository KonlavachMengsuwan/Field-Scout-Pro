"""Calibrate branch thresholds on validation photos and freeze the application for testing."""
from pathlib import Path
import subprocess,sys,time,hashlib
D=Path(__file__).resolve().parent
def run(*a):subprocess.run(list(a),check=True,cwd=D)
def ready(key):
    for _ in range(600):
        if (D/(key+'.json')).exists():return
        time.sleep(2)
    raise RuntimeError(key+' validation incomplete')
if '--wait'in sys.argv:ready('tiny')
run('node','calibrate.cjs')
if '--wait'in sys.argv:ready('potato')
run('node','calibrate.cjs','--potato')
run(sys.executable,'build.py','--fresh')
app=D.parents[1]/'outputs/Field-Scout-Pro-Detail-Edition.html'
print('Frozen app SHA256',hashlib.sha256(app.read_bytes()).hexdigest(),flush=True)
