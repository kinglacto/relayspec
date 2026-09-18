"""Record completed-job costs, benchmark contracts, and persistent artifact identity."""
import datetime
import math
import subprocess
from common import R, OLD, put, sha
import json
import control_r2 as s


def main():
    final = json.loads((R / 'results/final.json').read_text())
    assert all(x['exact_vs_saved_ar'] == 128 for x in final['variants'].values())
    records = json.loads((R / 'setup/jobs.json').read_text())
    ids = [x['slurm_job_id'] for x in records]
    raw = s.c.ssh('sacct -n -P -j ' + ','.join(ids)
                  + ' --format=JobID,State,ElapsedRaw,Start,End,AllocTRES%150')
    jobs = []
    by = {x['slurm_job_id']: x for x in records}
    for line in raw.splitlines():
        a = line.split('|')
        if a[0] not in by:
            continue
        assert a[1] == 'COMPLETED', (a[0], a[1])
        x = dict(by[a[0]], status=a[1], elapsed_seconds=int(a[2]),
                 start=a[3], end=a[4], allocated_tres=a[5])
        x['gpu_seconds'] = x['elapsed_seconds'] * x['gpu_count']
        assert f'gres/gpu={x["gpu_count"]}' in x['allocated_tres']
        jobs.append(x)
    assert len(jobs) == len(records)
    events = []
    for x in jobs:
        events.extend([(x['start'], x['gpu_count']), (x['end'], -x['gpu_count'])])
    active = maximum = 0
    for _, change in sorted(events):
        active += change
        maximum = max(maximum, active)
    assert maximum <= 4 and active == 0
    full = [x for x in jobs if x['stage'].startswith(('capture_full_', 'train_full_',
                                                      'full_export_check_', 'full_eval_'))]
    elapsed = lambda group: (datetime.datetime.fromisoformat(max(x['end'] for x in group))
                             - datetime.datetime.fromisoformat(min(x['start'] for x in group))).total_seconds()
    accounting = dict(jobs=jobs, maximum_active_gpus=maximum,
                      all_new_jobs_gpu_hours=sum(x['gpu_seconds'] for x in jobs) / 3600,
                      released_pipeline_gpu_hours=sum(x['gpu_seconds'] for x in full) / 3600,
                      released_pipeline_elapsed_seconds=elapsed(full),
                      all_new_jobs_elapsed_span_seconds=elapsed(jobs),
                      rounded_budget_gpu_hours=sum(math.ceil(x['elapsed_seconds'] / 60)
                                                   * x['gpu_count'] / 60 for x in jobs),
                      note='GPU allocation time includes model loading, warmup, export and shutdown. '
                           'Released pipeline includes capture, both fits, final-export checks and evaluation. '
                           'All-new-job total additionally includes implementation checks. Prior rollout '
                           'generation, old MSE fitting and reused control/AR runs are excluded.')
    put(R / 'results/accounting.json', accounting)

    keys = ['backend', 'compilation_mode', 'cudagraph_mode', 'batch_invariant',
            'async_scheduling', 'cap']
    expected = dict(backend='vllm', compilation_mode=0, cudagraph_mode='FULL_DECODE_ONLY',
                    batch_invariant=True, async_scheduling=False, cap=2048)
    ar_path = OLD / 'measurements/full/ar.json'
    ar = json.loads(ar_path.read_text())
    reference = {x['group_id']: x for x in ar['rows']}
    ar_seconds = sum(x['seconds'] for x in ar['rows'])
    rows = {}
    protocol = {}
    for label, value in final['variants'].items():
        loaded = [json.loads(__import__('pathlib').Path(p['path']).read_text())
                  for p in value['raw_sources']]
        assert all({k: p[k] for k in keys} == expected for p in loaded)
        data = [r for p in loaded for r in p['rows']]
        assert all(r['finish_reason'] == reference[r['group_id']]['finish_reason'] for r in data)
        assert all(d['device_name'] == 'NVIDIA L40S' for r in data for d in r['device'])
        rows[label] = data
        protocol[label] = dict(settings=expected, finish_reasons_match_saved_ar=True,
                               device_uuids=sorted({d['device_uuid'] for r in data for d in r['device']}),
                               cold_retries=sum(r['cold_seconds'] is not None for r in data),
                               setup_and_warmup_seconds=sum(p['setup_and_warmup_seconds'] for p in loaded),
                               speedup_vs_reused_ar=ar_seconds / value['seconds'])
    assert {k: ar[k] for k in keys} == expected
    put(R / 'results/protocol_audit.json', dict(passed=True, variants=protocol,
        ar_reference=dict(path=str(ar_path), sha256=sha(ar_path), seconds=ar_seconds),
        note='Same saved prompts and generation contract. Reused controls measured separately; '
             'no repeated-run timing inference or task-accuracy improvement claim.'))

    access = s.access()
    try:
        artifact_text = s.c.remote('''from pathlib import Path
import json, hashlib, subprocess
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
paths=[Path('exports/full')/k/'model.safetensors' for k in ['mapper','lora']]
paths += [Path('modules/full')/k/'final.pt' for k in ['mapper','lora']]
features=[json.loads(p.read_text()) for p in sorted(Path('features/full').glob('*.json'))]
versions=json.loads(subprocess.check_output(['/home/yashas.kotre/opsd/.venv/bin/python','-c',
 'import json,importlib.metadata as m; print(json.dumps({k:m.version(k) for k in ["torch","vllm","transformers","peft"]}))'],text=True))
print(json.dumps({'exports_and_trainable_checkpoints':[{'path':str(p),'bytes':p.stat().st_size,'sha256':digest(p)} for p in paths],
 'features':features,'versions':versions,'upstream_revision':subprocess.check_output(['git','-C','upstream/SpecForge','rev-parse','HEAD'],text=True).strip()}))
''')
    finally:
        s.c.ssh('scancel ' + access)
    put(R / 'results/artifact_manifest.json', json.loads(artifact_text))
    s.c.reconcile()
    print(json.dumps({k: v for k, v in accounting.items() if k != 'jobs'}, indent=2))
    print(json.dumps(protocol, indent=2))


if __name__ == '__main__':
    main()
