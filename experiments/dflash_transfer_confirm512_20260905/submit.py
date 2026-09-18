"""Submit one confirmation worker, with budget reservation and a2-GPU cap."""
from pathlib import Path
import json,subprocess,shlex,sys
root=Path(__file__).resolve().parents[2]
worker=int(sys.argv[1]);assert worker in (0,1)
u=(root/"username").read_text().strip();account=(root/"account").read_text().strip()
queue=subprocess.check_output(["ssh",u+"@turing.iiit.ac.in","squeue --me -h -o %b"],text=True)
allocated=sum(int(x.strip().split(":")[-1]) for x in queue.splitlines() if "gpu:" in x)
assert allocated+1<=2,(allocated,"Active/pending GPU cap")
p=root/"turing_budget.json";budget=json.loads(p.read_text());assert budget["concurrency_policy"]["max_concurrent_gpus"]==2
hours=.75;assert budget["remaining"]>=hours
family="dflash_transfer_confirm512_20260905"
reservation=dict(reservation_id="sd-confirm-w"+str(worker),gpu_count=1,max_runtime_seconds=2700,gpu_hours=hours,status="reserved_before_submission",family=family)
budget["active_reservations"].append(reservation);budget["reserved_active"]=round(budget["reserved_active"]+hours,6);budget["remaining"]=round(budget["remaining"]-hours,6);p.write_text(json.dumps(budget,indent=2)+"\n")
r="/tmp/yashas.kotre/spec_decode/experiments/"+family
cmd=["sbatch","--parsable","--account="+account,"--partition=u22","--qos=high","--nodelist=node12","--gres=gpu:1","--cpus-per-task=8","--mem=48G","--time=45","--job-name=sd-confirm-w"+str(worker),"--output="+r+"/setup/worker"+str(worker)+"-%j.log","--wrap","exec timeout 2640 bash "+shlex.quote(r+"/worker_"+str(worker)+".sh")]
s=subprocess.run(["ssh",u+"@turing.iiit.ac.in",shlex.join(cmd)],capture_output=True,text=True)
if s.returncode:
 budget["active_reservations"].remove(reservation);budget["reserved_active"]=round(budget["reserved_active"]-hours,6);budget["remaining"]=round(budget["remaining"]+hours,6);p.write_text(json.dumps(budget,indent=2)+"\n");raise RuntimeError(s.stderr)
reservation.update(status="submitted",slurm_job_id=s.stdout.strip().split(";")[0]);p.write_text(json.dumps(budget,indent=2)+"\n")
print(json.dumps(reservation))
