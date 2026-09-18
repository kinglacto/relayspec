"""One-off diagnostic only; never changes experiment reports or future sweep configs."""
from pathlib import Path
import subprocess,json,time,shlex
import controller as c
original_ssh=c.ssh
def ssh(cmd):
 if not cmd.startswith(('sacct ','squeue ')):return original_ssh(cmd)
 for attempt in range(12):
  try:return subprocess.check_output(['ssh','-o','ConnectTimeout=20','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=2',c.USER+'@turing.iiit.ac.in',cmd],text=True,timeout=60)
  except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:
   if isinstance(e,subprocess.CalledProcessError) and e.returncode!=255:raise
   if attempt==11:raise
   time.sleep(10)
c.ssh=ssh
R=Path(__file__).resolve().parent

def access():
 cmd=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist=node12','--cpus-per-task=1','--mem=2G','--time=15','--job-name=sd-naive-read','--output=/dev/null','--wrap','exec timeout 840 sleep 830']
 jid=ssh(shlex.join(cmd)).strip().split(';')[0]
 for _ in range(120):
  if 'RUNNING' in ssh('squeue -h -j '+jid+' -o %T'):return jid
  time.sleep(5)
 raise RuntimeError('CPU read access still queued: '+jid)
try:
 c.state('waiting_for_live_teacher_check');c.wait(['27716'])
 jid=access()
 try:
  raw=c.remote("from pathlib import Path\nimport json\ns=json.loads(Path('check/naive-r0.summary.json').read_text())\na=[json.loads(x) for x in Path('check/verifier.jsonl').read_text().splitlines()]\nrefs=json.loads(Path('check/naive-references.json').read_text())\nassert s['timing_valid'] and s['gpu_after'][0]['teacher_eager_prefills']>0\nassert a and all(x['passed'] for x in a) and all(x['passed'] for x in refs)\nprint(json.dumps({'passed':True,'checked_tokens':sum(x['checked_tokens'] for x in a),'live_teacher':s['gpu_after'],'references':refs}))")
  gate=json.loads(raw);(R/'check_gate.json').write_text(json.dumps(gate,indent=2)+'\n')
 finally:ssh('scancel '+jid)
 c.state('one_pass_evaluation');ids=[c.submit('worker_'+str(w)) for w in [0,1]];c.wait(ids)
 jid=access()
 try:
  script="""from pathlib import Path
import json
r=Path('.')
a=[];workers=[]
for w in [0,1]:
 p=r/('worker_'+str(w));z=[json.loads(x) for x in (p/'naive-r0.jsonl').read_text().splitlines()];assert len(z)==64 and [x['index'] for x in z]==list(range(w,128,2));assert all(x['timing_valid'] for x in z);a+=z
 workers.append(json.loads((p/'naive-r0.summary.json').read_text()))
assert len({x['group_id'] for x in a})==128
t=sum(x['wall_seconds'] for x in a);n=sum(x['output_tokens'] for x in a)
previous=json.loads(Path('/tmp/yashas.kotre/spec_decode/experiments/dflash_rollout_length_20260905/evaluation2048/summary.json').read_text())['stats']
result=dict(purpose='disposable diagnostic; excluded from studies',prompts=128,max_new_tokens=2048,request_seconds=t,output_tokens=n,tokens_per_second=n/t,wall_speedup_vs_previous_ar8=previous['ar8']['request_seconds']/t,throughput_speedup_vs_previous_ar8=(n/t)/previous['ar8']['tokens_per_second'],wall_speedup_vs_previous_native8=previous['native8']['request_seconds']/t,throughput_ratio_vs_previous_native8=(n/t)/previous['native8']['tokens_per_second'],controls='previous128 same problem/prompt IDs and settings; different execution time and potentially GPU assignment',workers=workers)
Path('result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
"""
  result=json.loads(c.remote(script));(R/'result.json').write_text(json.dumps(result,indent=2)+'\n')
  print('ONE_OFF_RESULT',json.dumps({k:v for k,v in result.items() if k!='workers'}),flush=True)
 finally:ssh('scancel '+jid)
 c.reconcile();c.state('complete; no study table or experiment log modified')
except Exception as e:c.state('stopped: '+repr(e));raise
