"""Read-only monitor for this campaign's recorded jobs; no submissions/cancellations."""
import argparse,datetime,json,subprocess,time
from pathlib import Path
p=Path(__file__).resolve().parent
args=argparse.ArgumentParser();args.add_argument('--wait-seconds',type=int,default=1800);a=args.parse_args()
time.sleep(a.wait_seconds)
state=json.loads((p/'validation/e2_launch.json').read_text())
ids=[j['job_id'] for j in state['jobs']]
assert all(j.isdigit() for j in ids)
host=(p.parents[1]/'username').read_text().strip()+'@turing.iiit.ac.in'
cmd='sacct -P -n -j '+','.join(ids)+' --format=JobIDRaw,State,ElapsedRaw,AllocTRES,ExitCode; squeue -h -j '+','.join(ids)+' -o "%.18i %.9T %.10M %.15R %.12b"'
r=subprocess.run(['ssh','-o','ConnectTimeout=20',host,cmd],capture_output=True,text=True,timeout=90)
result=dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
(p/'validation/e2_latest_poll.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
