"""Verified project-only feature mirror to identical idle L40S node07."""
from pathlib import Path
import sys,json,subprocess,shlex,time,concurrent.futures
import controller as c
R=Path(__file__).resolve().parent;BASE='/tmp/yashas.kotre/spec_decode'
def remote(node,code):return subprocess.check_output(['ssh',c.USER+'@turing.iiit.ac.in','ssh '+node+' '+shlex.quote('cd '+BASE+' && python3 -')],input=code,text=True)
def grant(node):
 args=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist='+node,'--cpus-per-task=2','--mem=4G','--time=60','--job-name=sd-feature-mirror','--output=/dev/null','--wrap','sleep 3540']
 jid=c.ssh(shlex.join(args)).strip().split(';')[0]
 for _ in range(100):
  if c.ssh('squeue -h -j '+jid+' -o %T').strip()=='RUNNING':return jid
  time.sleep(3)
 raise RuntimeError('CPU access not running '+jid)
def main():
 jobs=[];start=time.perf_counter()
 try:
  jobs=[grant('node06'),grant('node07')]
  select="""from pathlib import Path
import json
r=Path('.');roots=['model_staging/dflash_qwen3_4b','experiments/dflash_lora_objective_20260907/upstream/SpecForge','experiments/dflash_nanocoder_scale_20260909/features/expanded','experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime']
files=[]
for root in roots:
 for p in (r/root).rglob('*'):
  if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts:files.append(p)
files+=list((r/'experiments/dflash_lora_pilot_20260906').glob('*.py'))
files+=[r/'experiments/dflash_nanocoder_20260909/modules/full/fusion_r56/final.pt']
assert all(p.resolve().is_relative_to(r.resolve()) for p in files)
print(json.dumps({str(p):p.stat().st_size for p in files}))
"""
  files=json.loads(remote('node06',select));c.write(R/'setup/mirror_files.json',files)
  dest=json.loads(remote('node07',"from pathlib import Path\nimport json\nnames="+repr(list(files))+"\nprint(json.dumps({n:Path(n).stat().st_size for n in names if Path(n).is_file()}))"))
  missing=[p for p in files if dest.get(p)!=files[p]];total=sum(files[p] for p in missing);print('MIRROR_BYTES',total,'FILES',len(missing),flush=True)
  remote('node06',"from pathlib import Path\nPath('experiments/dflash_nanocoder_objectives_20260909/setup/mirror_copy.txt').write_text("+repr('\n'.join(missing)+'\n')+")")
  if missing:
   src='cd '+BASE+' && tar -h -cf - -T experiments/dflash_nanocoder_objectives_20260909/setup/mirror_copy.txt'
   dst='cd '+BASE+' && tar -xf -'
   cmd='set -o pipefail; ssh node06 '+shlex.quote(src)+' | ssh node07 '+shlex.quote(dst)
   subprocess.run(['ssh',c.USER+'@turing.iiit.ac.in','bash -c '+shlex.quote(cmd)],check=True)
  print('COPY_FINISHED',round(time.perf_counter()-start,1),flush=True)
  hashcode="from pathlib import Path\nimport hashlib,json\nnames="+repr(list(files))+"\nout={}\nfor n in names:\n h=hashlib.sha256()\n with Path(n).open('rb') as f:\n  for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)\n out[n]=h.hexdigest()\nprint(json.dumps(out))"
  with concurrent.futures.ThreadPoolExecutor(2) as pool:a,b=list(pool.map(lambda node:json.loads(remote(node,hashcode)),['node06','node07']))
  bad=[n for n in a if a[n]!=b[n]]
  c.write(R/'validation/mirror_node07.json',{'passed':not bad,'copied_bytes':total,'verified_bytes':sum(files.values()),'files':len(files),'sha256':a,'disagreements':bad,'seconds':time.perf_counter()-start,'cpu_jobs':jobs,'source':'node06 project','destination':'node07 project','source_retained':True});assert not bad,bad
  print('MIRROR_VERIFIED',len(a),round(time.perf_counter()-start,1),flush=True)
 finally:
  for j in jobs:c.ssh('scancel '+j)
if __name__=='__main__':main()
