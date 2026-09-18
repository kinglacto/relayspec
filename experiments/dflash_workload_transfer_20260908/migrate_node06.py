"""CPU-only project-scoped migration. Never copies unrelated homes or caches."""
from common import *
import controller_node06 as c
import subprocess,shlex,time
ROOT='/tmp/yashas.kotre/spec_decode'
def allocation(node):
 cmd=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist='+node,'--cpus-per-task=1','--mem=2G','--time=30','--job-name=sd-migrate-'+node,'--output=/dev/null','--wrap','sleep 1740']
 jid=c.ssh(shlex.join(cmd)).strip().split(';')[0]
 for _ in range(120):
  if c.ssh('squeue -h -j '+jid+' -o %T').strip()=='RUNNING':return jid
  time.sleep(5)
 raise RuntimeError('CPU access queued '+jid)
def remote(node,code):
 return subprocess.check_output(['ssh',c.USER+'@turing.iiit.ac.in','ssh '+node+" 'python3 -'"],input=code,text=True)
def main():
 jobs=[]
 try:
  for node in ['node07','node06']:jobs.append(allocation(node))
  roots=['model_staging/dflash_qwen3_4b/target','model_staging/dflash_qwen3_4b/draft','model_staging/qwen3_4b_math_lora_20260906/math_grpo','model_staging/qwen3_4b_subtitle_lora_20260908','experiments/dflash_lora_objective_20260907/upstream/SpecForge','experiments/dflash_workload_transfer_20260908/exports/full']
  roots += ['experiments/dflash_lora_rank_20260907/exports/full/'+x for x in ['fusion_r56','draft_r3','fusion_svd2_from_r56']]
  code="from pathlib import Path\nimport json\nr=Path("+repr(ROOT)+")\nroots="+repr(roots)+"\nfiles=[]\nfor name in roots:\n p=r/name\n assert p.exists(),name\n files += [x for x in p.rglob('*') if x.is_file() and '__pycache__' not in x.parts and '.git' not in x.parts]\nfiles += list((r/'experiments/dflash_lora_pilot_20260906').glob('*.py'))\nfiles += [r/'experiments/acceptance_metrics.py',r/'experiments/dflash_lora_pilot_20260906/setup/math_train.json',r/'experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime/sitecustomize.py']\nassert all(x.resolve().is_relative_to(r) for x in files)\nnames=sorted({str(x.relative_to(r)) for x in files})\np=r/'experiments/dflash_workload_transfer_20260908/setup/migration_filelist.txt'\np.write_text('\\n'.join(names)+'\\n')\nprint(json.dumps({'files':names,'bytes':sum((r/n).stat().st_size for n in names)}))"
  manifest=json.loads(remote('node07',code));put(R/'setup/migration_node06_files.json',manifest);print('COPY_BYTES',manifest['bytes'],flush=True)
  print(remote('node06',"from pathlib import Path\nimport os,shutil,json\nos.umask(0o077)\nr=Path("+repr(ROOT)+")\nr.mkdir(parents=True,exist_ok=True)\nfor p in [r,r.parent]:p.chmod(0o700)\nfor d in ['ipc','datasets/hf_cache','experiments/dflash_transfer_cost_pilot_20260905/setup/cache']: (r/d).mkdir(parents=True,exist_ok=True)\nprint(json.dumps({'free':shutil.disk_usage(r).free}))"),flush=True)
  src='cd '+ROOT+' && tar -chf - -T experiments/dflash_workload_transfer_20260908/setup/migration_filelist.txt'
  dst='cd '+ROOT+' && tar -xf -'
  command='set -o pipefail; ssh node07 '+shlex.quote(src)+' | ssh node06 '+shlex.quote(dst)
  subprocess.run(['ssh',c.USER+'@turing.iiit.ac.in',command],check=True)
  # Local source and contracts are authoritative; transfer them directly to node06.
  names=[str(p.relative_to(BASE)) for p in R.rglob('*') if p.is_file() and (p.suffix=='.py' or 'setup' in p.relative_to(R).parts or 'validation' in p.relative_to(R).parts or ('measurements' in p.relative_to(R).parts and p.name=='ar.json')) and '__pycache__' not in p.parts]
  tar=subprocess.Popen(['tar','-cf','-','-C',str(BASE),*names],stdout=subprocess.PIPE)
  subprocess.run(['ssh',c.USER+'@turing.iiit.ac.in','ssh node06 '+shlex.quote(dst)],stdin=tar.stdout,check=True);tar.wait();assert tar.returncode==0
  # Stream hashes independently at both ends; do not load large weights into RAM.
  hashcode="from pathlib import Path\nimport hashlib,json\nr=Path("+repr(ROOT)+")\nnames="+repr(manifest['files'])+"\nout={}\nfor name in names:\n h=hashlib.sha256()\n with (r/name).open('rb') as f:\n  while chunk:=f.read(8388608):h.update(chunk)\n out[name]=h.hexdigest()\nprint(json.dumps(out))"
  a=json.loads(remote('node07',hashcode));b=json.loads(remote('node06',hashcode));assert a==b
  put(R/'validation/migration_node06.json',{'passed':True,'files':len(a),'bytes':manifest['bytes'],'sha256':a,'cpu_jobs':jobs})
  print('MIGRATION_VERIFIED',len(a),'files',flush=True)
 finally:
  for j in jobs:c.ssh('scancel '+j)
if __name__=='__main__':main()
