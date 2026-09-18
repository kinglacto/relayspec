"""Numerically consistent re-evaluation; no retraining or historical overwrite."""
import sys,json,subprocess,shlex,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'dflash_lora_pilot_20260906'))
import sweep_r3 as s
s.R=R;s.REMOTE='/tmp/yashas.kotre/spec_decode/experiments/'+R.name
s.c.HERE=R;s.c.REMOTE=s.REMOTE
variant='C_l4096_n16384_added_linear'
def sync():
 jid=s.access()
 try:
  names=['benchmark_equivalence_r1.py','run_equivalence.py']+[str(p.relative_to(R)) for p in (R/'setup').glob('eq_*sh')]
  tar=subprocess.Popen(['tar','-cf','-','-C',str(R),*names],stdout=subprocess.PIPE)
  subprocess.run(['ssh',s.c.USER+'@turing.iiit.ac.in','ssh node12 '+shlex.quote('tar -xf - -C '+s.REMOTE)],stdin=tar.stdout,check=True)
  tar.wait();assert tar.returncode==0
 finally:s.c.ssh('scancel '+jid)
s.sync=sync
def launch(phase):
 extra='export VLLM_BATCH_INVARIANT=1\nunset SD_VERIFIER_AUDIT\nunset SD_EQ_EAGER'
 stages=[]
 if phase=='probe':
  jobs=[('ar8',0,1,False),('native8',0,1,False),('mapped',0,1,False),('ar8',0,1,True)]
  count=8;cap=256
 elif phase=='full':
  gate=json.loads((R/'validation/equivalence_gate.json').read_text())
  assert gate['passed'] and gate['manually_audited']
  assert gate['benchmark_sha256']==hashlib.sha256((R/'benchmark_equivalence_r1.py').read_bytes()).hexdigest()
  jobs=[(side,w,2,False) for side in ('native8','mapped') for w in (0,1)]
  count=128;cap=2048
 else:raise ValueError(phase)
 for side,worker,workers,eager in jobs:
  tag='equivalence_'+phase+('_eager' if eager else '')
  mode=str(Path(s.REMOTE)/'setup/variants'/f'{variant}.json') if side=='mapped' else side
  env=extra+('\nexport SD_EQ_EAGER=1' if eager else '')
  stages.append(s.shell(f'eq_{phase}_{side}_{worker}'+('_eager' if eager else ''),f'python benchmark_equivalence_r1.py {mode} --split eval --count {count} --cap {cap} --tag {tag} --worker-index {worker} --workers {workers}',env))
 s.c.state('token_equivalence_'+phase)
 s.tasks(stages)
 jid=s.access()
 try:
  raw=s.c.remote('from pathlib import Path\nimport json\nprint(json.dumps({str(p):p.read_text() for p in Path("measurements").glob("equivalence_'+phase+'*/worker_*/*") if p.is_file()}))')
  for name,txt in json.loads(raw).items():
   p=R/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(txt)
 finally:s.c.ssh('scancel '+jid)
 s.c.state('token_equivalence_'+phase+'_complete_pending_audit')
if __name__=='__main__':launch(sys.argv[1])
