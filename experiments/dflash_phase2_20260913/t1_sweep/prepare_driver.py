"""Expand paired positions on two GPUs, verify receipts, copy thin cache, release MSE."""
from pathlib import Path
import subprocess,json,shutil,hashlib,time
R=Path('/scratch/node08/yashas.kotre/spec_decode/experiments/dflash_phase2_20260913');D=Path(str(R).replace('node08','node09'));Q=Path('/home/yashas.kotre/spec_decode/phase2_shared_audit/full_queue');PY='/home/yashas.kotre/opsd/.venv/bin/python';ps=[]
for w in range(2):
 n=f'T1_sweep_prepare_mse_{w}';alloc=json.loads((R/'launch_state/allocations.json').read_text())['node08'];cmd=['srun','--jobid='+alloc,'--ntasks=1','--exact','--exclusive','--gres=gpu:1','--cpus-per-task=6','--mem=65G','--chdir=/tmp/yashas.kotre/spec_decode',PY,'experiments/dflash_phase2_20260913/launch_state/stage_runner.py',n,PY,'experiments/dflash_phase2_20260913/t1_sweep/prepare_mse.py','--workers','2','--worker',str(w)]
 f=(Q/(n+'.log')).open('ab');p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);(Q/(n+'.claim')).write_text(json.dumps({'pid':p.pid,'node':'node08','allocation':alloc,'gpus':1,'command':cmd}));ps.append((p,f))
for p,f in ps:assert p.wait()==0;f.close()
root=R/'t1_sweep/mse_cache';files=list(root.glob('*.pt'));assert len(files)==16384
receipts=[json.loads((root/f'worker{w}.json').read_text()) for w in range(2)]
checks=[x for r in receipts for x in r['comparisons']];assert len(checks)==4096
assert all(x['max_abs_source_difference']==0 for x in checks)
dst=D/'t1_sweep/mse_cache';dst.mkdir(parents=True,exist_ok=True)
for f in files:
 d=dst/f.name
 if not d.exists():shutil.copy2(f,d)
 assert hashlib.sha256(f.read_bytes()).digest()==hashlib.sha256(d.read_bytes()).digest()
z={'passed':True,'manual_audit':'Eight preflight examples exactly matched old source positions; all4096 expanded samples checked identically. MSE128 three-update preflight passed.','cache_records':len(files),'source_comparisons':len(checks),'generated_tokens':0,'verified_transfer':True,'finished':time.time()}
(R/'t1_sweep/ready_mse.json').write_text(json.dumps(z,indent=2))
