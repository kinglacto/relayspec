"""Queue replacement bounded integration gates after priority standalone jobs."""
from pathlib import Path
import sys,json,shlex,fcntl
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
c.reconcile();base='/tmp/yashas.kotre/spec_decode'
parents=[x['slurm_job_id'] for x in json.loads((R/'setup/jobs.json').read_text()) if x['phase']=='full'];assert len(parents)==12
jobs=[]
for stage in ['oracle','learned','math_probes','kicad_probes','nanocoder_probes']:
 if stage in ['oracle','learned']:
  family='dflash_fivew_deployment_20260912';extra=f'export SD_ROUTE_MODE={stage} SD_PORT={18990 if stage=="oracle" else 18991} SD_GATE_ONLY=1 SD_MODES="ar native mapped"; bash run.sh'
 else:
  family='dflash_fivew_probes_20260912';extra=f'export SD_DOMAIN={stage.removesuffix("_probes")} SD_GATE_ONLY=1; bash stage1.sh'
 cmd=f'cd {base}/experiments/{family}; export PYTHON_BIN=/home/yashas.kotre/opsd/.venv/bin/python; export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; export XDG_CACHE_HOME={base}/experiments/dflash_performance_20260912/cache; export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton VLLM_CONFIG_ROOT=$XDG_CACHE_HOME/config TMPDIR={base}/ipc; '+extra
 # Gates only. Manual source/numerical audit is required before releasing full studies.
 args=['sbatch','--parsable','--account='+c.ACCOUNT,'--partition=u22','--qos=high','--nodelist=node09','--gres=gpu:1','--cpus-per-task=8','--mem=64G','--time=180','--dependency=afterok:'+':'.join(parents),'--job-name=sd-opt-'+stage,'--output='+base+'/experiments/'+family+'/setup/optimized_'+stage+'-%j.log','--wrap',cmd]
 with (ROOT/'turing_budget.json').open('r+') as f:
  fcntl.flock(f,fcntl.LOCK_EX);b=json.load(f);assert b['remaining']>=3
  jid=c.ssh(shlex.join(args)).strip().split(';')[0];assert jid.isdigit()
  b['active_reservations'].append(dict(slurm_job_id=jid,gpu_count=1,gpu_hours=3,max_runtime_seconds=10800,family=family,status='submitted'))
  b['reserved_active']=sum(x['gpu_hours'] for x in b['active_reservations']);b['remaining']=b['approved']-b['used']-b['reserved_active'];f.seek(0);json.dump(b,f,indent=2);f.truncate()
 jobs.append(dict(stage=stage,slurm_job_id=jid,node='node09',scope='bounded optimized integration gates',dependency=parents));(R/'setup/followups.json').write_text(json.dumps(jobs,indent=2));print(jobs[-1],flush=True)
