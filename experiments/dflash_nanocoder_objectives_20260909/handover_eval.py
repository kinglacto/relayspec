"""Move small learned/evaluation artifacts to node07; retain all node06 sources."""
from migrate_auf import *
def main():
 jobs=[];start=time.perf_counter()
 try:
  jobs=[grant('node06'),grant('node07')]
  print(remote('node06',"import subprocess,os\nfor d in ['math','kicad']:subprocess.run(['/home/yashas.kotre/opsd/.venv/bin/python','experiments/dflash_steering_20260909/calibrate_reader.py'],env={**os.environ,'SD_DOMAIN':d,'OMP_NUM_THREADS':'2'},check=True)"),flush=True)
  select="""from pathlib import Path
import json
roots=['experiments/dflash_nanocoder_objectives_20260909','experiments/dflash_steering_20260909','experiments/dflash_nanocoder_scale_20260909/features/probe_all','experiments/dflash_nanocoder_dense_20260909/exports/dense','experiments/dflash_nanocoder_20260909/adapter','experiments/dflash_nanocoder_20260909/measurements/full_ar','experiments/dflash_kicad_mechanism_20260908/adapter','model_staging/qwen3_4b_math_lora_20260906/math_grpo','experiments/dflash_coding_lora_20260908/adapter','experiments/dflash_coding_lora_20260908/modules/full/fusion_r56','experiments/dflash_coding_diagnosis_20260909/features/adapted_math','experiments/dflash_coding_diagnosis_20260909/features/adapted_kicad']
files=[]
for root in roots:
 for p in Path(root).rglob('*'):
  if not p.is_file() or '__pycache__' in p.parts:continue
  if root.endswith(('dflash_nanocoder_objectives_20260909','dflash_steering_20260909')) and 'features' in p.parts:continue
  if p.name=='jobs.json':continue
  if 'exports' in p.parts and any('check' in x for x in p.parts[p.parts.index('exports')+1:]):continue
  files.append(p)
files += [Path(p) for p in ['experiments/dflash_kicad_mapping_20260908/setup/train.json','experiments/dflash_kicad_mapping_20260908/setup/eval.json','experiments/dflash_lora_pilot_20260906/setup/math_train.json','experiments/dflash_workload_transfer_20260908/setup/math_eval.json','experiments/dflash_workload_transfer_20260908/position_metrics.py','experiments/acceptance_metrics.py','experiments/dflash_lora_pilot_20260906/resume_state.py']]
bad=[str(p) for p in files if not p.is_file() or not p.resolve().is_relative_to(Path('.').resolve())]
assert not bad,bad
print(json.dumps({str(p):p.stat().st_size for p in files}))
"""
  files=json.loads(remote('node06',select));c.write(R/'setup/eval_mirror_files.json',files)
  remote('node06',"from pathlib import Path\nPath('experiments/dflash_nanocoder_objectives_20260909/setup/eval_mirror_copy.txt').write_text("+repr('\n'.join(files)+'\n')+")")
  src='cd '+BASE+' && tar -cf - -T experiments/dflash_nanocoder_objectives_20260909/setup/eval_mirror_copy.txt';dst='cd '+BASE+' && tar -xf -'
  subprocess.run(['ssh',c.USER+'@turing.iiit.ac.in','bash -c '+shlex.quote('set -o pipefail; ssh node06 '+shlex.quote(src)+' | ssh node07 '+shlex.quote(dst))],check=True)
  hashcode="from pathlib import Path\nimport hashlib,json\nnames="+repr(list(files))+"\nout={}\nfor n in names:\n h=hashlib.sha256()\n with Path(n).open('rb') as f:\n  for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)\n out[n]=h.hexdigest()\nprint(json.dumps(out))"
  with concurrent.futures.ThreadPoolExecutor(2) as pool:a,b=list(pool.map(lambda node:json.loads(remote(node,hashcode)),['node06','node07']))
  bad=[n for n in a if a[n]!=b[n]]
  (R/'validation').mkdir(exist_ok=True);c.write(R/'validation/eval_mirror_node07.json',{'passed':not bad,'logical_bytes':sum(files.values()),'sha256':a,'disagreements':bad,'seconds':time.perf_counter()-start,'cpu_jobs':jobs});assert not bad,bad
  # A future new process reads this setting. Existing training jobs are done.
  for name in ['dflash_nanocoder_objectives_20260909','dflash_steering_20260909','dflash_serving_traffic_20260909','dflash_steering_causality_20260909']:
   p=R.parent/name/'setup/execution_node.txt';p.write_text('node07\n')
  print('EVAL_HANDOVER_VERIFIED',len(files),flush=True)
 finally:
  for j in jobs:c.ssh('scancel '+j)
if __name__=='__main__':main()
