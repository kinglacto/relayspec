"""Account for every study job and preserve source/data/result provenance."""
from common import *
import control as s

def main():
    s.c.reconcile();jobs=json.loads((R/'setup/jobs.json').read_text());ids=[x['slurm_job_id'] for x in jobs]
    raw=s.c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw,Start,End,AllocTRES')
    by={x['slurm_job_id']:x for x in jobs};records=[]
    for line in raw.splitlines():
        a=line.split('|')
        if a[0] not in by:continue
        x=dict(by[a[0]],state=a[1],elapsed_seconds=int(a[2]),start=a[3],end=a[4],allocated_resources=a[5]);x['gpu_hours']=x['gpu_count']*x['elapsed_seconds']/3600;records.append(x)
    assert len(records)==len(jobs)
    put(R/'results/accounting.json',{'jobs':records,'actual_gpu_hours':sum(x['gpu_hours'] for x in records),'full_fit_gpu_hours':sum(x['gpu_hours'] for x in records if x['stage'].startswith('train_')),'includes_failed_and_validation_jobs':True})
    put(R/'results/provenance.json',{'source_sha256':{str(p.relative_to(R)):sha(p) for p in R.glob('*.py')},
        'recipes_sha256':{str(p.relative_to(R)):sha(p) for p in (R/'setup').glob('*.sh')},
        'parent_manifest':str(PREV/'results/artifact_manifest.json'),
        'parent_dataset_contract_sha256':sha(OLD/'setup/math_contract.json'),
        'parent_training_prompts_sha256':sha(OLD/'setup/math_train.json'),
        'original_evaluation_prompts_sha256':sha(OLD/'setup/math_eval.json'),
        'fresh_evaluation_prompts_sha256':sha(R/'setup/confirmation_eval.json')})
if __name__=='__main__':main()
