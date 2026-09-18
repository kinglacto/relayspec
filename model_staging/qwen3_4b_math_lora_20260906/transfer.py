"""Stream local verified adapters through master to node12, then verify all bytes."""
import datetime,hashlib,json,shlex,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
USER=(ROOT/'username').read_text().strip();ACCOUNT=(ROOT/'account').read_text().strip()
REMOTE='/tmp/yashas.kotre/spec_decode/model_staging/'+R.name

def ssh(cmd):return subprocess.check_output(['ssh','-o','ConnectTimeout=20',USER+'@turing.iiit.ac.in',cmd],text=True,timeout=90)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(4*1024*1024):h.update(b)
 return h.hexdigest()
def main():
 manifest=json.loads((R/'manifest.json').read_text());assert manifest['complete']
 files={str(p.relative_to(R)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in R.rglob('*') if p.is_file() and p.name not in ('transfer.log','transfer_receipt.json') and '__pycache__' not in str(p) and 'math_sft' not in p.parts}
 assert all(not x.endswith('.part') for x in files)
 job=ssh(shlex.join(['sbatch','--parsable','--account='+ACCOUNT,'--partition=u22','--qos=high','--nodelist=node12','--cpus-per-task=1','--mem=2G','--time=30','--chdir=/tmp/yashas.kotre/spec_decode','--job-name=sd-lora-transfer','--output=/dev/null','--wrap','sleep 1740'])).strip().split(';')[0]
 print('CPU access job',job,flush=True)
 start=time.time()
 try:
  for _ in range(200):
   if 'RUNNING' in ssh('squeue -h -j '+job+' -o %T'):break
   time.sleep(3)
  else:raise RuntimeError('CPU allocation still queued')
  cmd='mkdir -p '+shlex.quote(REMOTE)+' && tar -xf - -C '+shlex.quote(REMOTE)
  tar=subprocess.Popen(['tar','-cf','-','-C',str(R),*files],stdout=subprocess.PIPE)
  try:subprocess.run(['ssh',USER+'@turing.iiit.ac.in','ssh node12 '+shlex.quote(cmd)],stdin=tar.stdout,check=True)
  finally:tar.stdout.close()
  assert tar.wait()==0
  code='''import hashlib,json
from pathlib import Path
r=Path('''+repr(REMOTE)+''')
expected=json.loads('''+repr(json.dumps(files))+''')
for name,meta in expected.items():
 p=r/name;h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(4*1024*1024):h.update(b)
 assert h.hexdigest()==meta['sha256'] and p.stat().st_size==meta['bytes'],name
print(json.dumps({'verified_files':len(expected),'verified_bytes':sum(x['bytes'] for x in expected.values()),'all_sha256_match':True}))
'''
  result=json.loads(subprocess.check_output(['ssh',USER+'@turing.iiit.ac.in','ssh node12 '+shlex.quote('cd '+REMOTE+' && python3 -')],input=code,text=True))
  result.update(remote=REMOTE,cpu_access_job=job,gpu_jobs_launched=0,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),transfer_and_verify_wall_seconds=time.time()-start)
  (R/'transfer_receipt.json').write_text(json.dumps(result,indent=2))
  command='cat > '+shlex.quote(REMOTE+'/transfer_receipt.json')
  subprocess.run(['ssh',USER+'@turing.iiit.ac.in','ssh node12 '+shlex.quote(command)],input=json.dumps(result,indent=2),text=True,check=True)
  print(json.dumps(result),flush=True)
 finally:ssh('scancel '+job)
if __name__=='__main__':main()
