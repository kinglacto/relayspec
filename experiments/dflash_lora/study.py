"""Build the final LoRA collection from explicitly selected, token-verified records.

CPU-only: this command never submits jobs or imports an inference framework.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
FAMILIES=dict(pilot='dflash_lora_pilot_20260906',objective='dflash_lora_objective_20260907',
              rank='dflash_lora_rank_20260907',controls='dflash_lora_decisive_20260907',
              workload='dflash_workload_transfer_20260908')
P={k:ROOT/'experiments'/v for k,v in FAMILIES.items()}
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+'\n')
def collect(paths):
    rows=[]
    for p in paths:
        d=read(p);assert d.get('complete'),p;rows+=d['rows']
    assert len(rows)==128 and len({x['group_id'] for x in rows})==128,paths
    return rows
def csvfile(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def build():
    entries=[]
    ar0=[P['pilot']/'measurements/full/ar.json']
    native0=sorted((P['pilot']/'measurements/acceptance128_20260907').glob('native_part*.json'))
    mse=sorted((P['pilot']/'measurements/acceptance128_20260907').glob('mapped_part*.json'))
    ar={k:sorted((P['rank']/f'measurements/confirmation_{k}_full_ar').glob('ar_part*.json')) for k in ['base','adapted']}
    native={k:[P['rank']/f'measurements/confirmation_{k}_full_original/native.json'] for k in ar}
    def add(study,cohort,variant,paths,refs,control):entries.append((study,cohort,variant,paths,refs,control))
    for v,paths in [('AR',ar0),('Original',native0),('MSE mapper',mse)]:add('pilot','GSM8K/test128',v,paths,ar0,native0)
    for v,paths in [('AR',ar0),('Original',native0),('MSE mapper',mse),('CE mapper',sorted((P['objective']/'measurements/full_mapper').glob('mapped_part*.json'))),('Body LoRA r112',sorted((P['objective']/'measurements/full_lora').glob('mapped_part*.json')))]:add('objective','GSM8K/test128',v,paths,ar0,native0)
    for v,paths in [('AR',ar0),('Original',native0)]:add('rank','screening/adapted',v,paths,ar0,native0)
    for target in ar:add('rank','heldout/'+target,'AR',ar[target],ar[target],native[target])
    for x in read(P['rank']/'results/global_token_audit.json')['records']:
        assert x['exact']==128 and not x['differences']
        p=P['rank']/x['path'];assert digest(p)==x['sha256']
        target=x['reference'];name=p.parent.name
        cohort='screening/adapted' if target=='original' else 'heldout/'+target
        if name.startswith('repeat_full_'):cohort+=' / '+name.split('_')[3];variant='_'.join(name.split('_')[4:])
        else:
            variant=name
            for prefix in ['body_compression_full_adapted_full_','confirmation_'+target+'_full_','compression_full_','full_']:
                if variant.startswith(prefix):variant=variant[len(prefix):];break
        add('rank',cohort,variant,[p],ar0 if target=='original' else ar[target],native0 if target=='original' else native[target])
    for target in ar:
        for v,paths in [('AR',ar[target]),('Original',native[target]),('adapted_fusion_r56',[P['rank']/f'measurements/confirmation_{target}_full_fusion_r56/mapped.json']),('adapted_body_r3',[P['rank']/f'measurements/confirmation_{target}_full_draft_r3/mapped.json'])]:add('controls','heldout/'+target,v,paths,ar[target],native[target])
        for v in ['base_fusion_r56','base_draft_r3','base_fusion_r2','adapted_fusion_r2']:
            add('controls','heldout/'+target,v,[P['controls']/f'measurements/mathfull_{target}_{v}/mapped.json'],ar[target],native[target])
    conditions=[('math','math',['original','math_fusion','math_body','math_rank2','subtitle_fusion','subtitle_body','subtitle_rank2']),('subtitle','subtitle',['original','math_fusion','math_body','math_rank2','subtitle_fusion','subtitle_body','subtitle_rank2']),('math','base',['original','math_fusion','subtitle_fusion']),('subtitle','base',['original','math_fusion','subtitle_fusion'])]
    for w,t,vs in conditions:
        refs=[P['workload']/f'measurements/node06full_{w}_{t}_ar/ar.json'];control=[P['workload']/f'measurements/node06full_{w}_{t}_original/native.json']
        for v in ['AR']+vs:add('workload',w+'/'+t,v,[P['workload']/f'measurements/node06full_{w}_{t}_{"ar" if v=="AR" else v}/{"ar" if v=="AR" else "native" if v=="original" else "mapped"}.json'],refs,control)
    metrics=[];provenance={}
    for study,cohort,v,paths,refs,control in entries:
        rows=collect(paths);ref={x['group_id']:x for x in collect(refs)};assert {x['group_id'] for x in rows}==set(ref)
        assert all(x['output_ids']==ref[x['group_id']]['output_ids'] and x['finish_reason']==ref[x['group_id']]['finish_reason'] for x in rows),(study,v)
        sec=sum(x['seconds'] for x in rows);n=sum(len(x['output_ids']) for x in rows)
        counts=all('verification_iterations' in x for x in rows)
        a=sum(x.get('accepted_draft_tokens',0) for x in rows) if counts else None
        steps=sum(x.get('verification_iterations',0) for x in rows) if counts else None
        proposals=sum(x.get('proposed_draft_tokens',0) for x in rows) if counts else None
        m=dict(study=study,cohort=cohort,variant=v,prompts=128,exact=128,tokens=n,seconds=sec,tokens_per_second=n/sec,
               speedup_native=sum(x['seconds'] for x in collect(control))/sec,speedup_AR=sum(x['seconds'] for x in ref.values())/sec,
               tau=1+a/steps if counts else None,draft_only_mean=a/steps if counts else None,
               accepted_tokens=a,verification_steps=steps,proposed_tokens=proposals,acceptance_rate=a/proposals if counts else None,
               stopped=sum(x['finish_reason']=='stop' for x in rows),capped=sum(x['finish_reason']=='length' for x in rows),
               max_allocated_bytes=max((d.get('allocated',0) for x in rows for d in x.get('device',[])),default=0) or None,
               setup_warmup_seconds=sum(read(p)['setup_and_warmup_seconds'] for p in paths) if all('setup_and_warmup_seconds' in read(p) for p in paths) else None,
               raw_sources=[str(p.relative_to(ROOT)) for p in paths])
        keys=sorted(ref);by={x['group_id']:x for x in rows};base={x['group_id']:x for x in collect(control)}
        seed=20260908 if study=='workload' else 20260907
        ix=np.random.default_rng(seed).integers(0,128,size=(10000,128))
        bt=np.array([base[k]['seconds'] for k in keys]);vt=np.array([by[k]['seconds'] for k in keys])
        m['paired_prompt_bootstrap95_native']=np.quantile(bt[ix].sum(1)/vt[ix].sum(1),[.025,.975]).tolist()
        m['bootstrap_seed']=seed
        if all('accepted_by_position' in x for x in rows):
            positions=[sum(x['accepted_by_position'][k] for x in rows) for k in range(15)];assert sum(positions)==a
            m['accepted_by_position']=positions
        metrics.append(m)
        for p in paths+refs+control:provenance[str(p.relative_to(ROOT))]=digest(p)
    put(HERE/'results/metrics.json',metrics)
    columns=[k for k in metrics[0] if k!='raw_sources'];csvfile(HERE/'results/metrics.csv',[{k:m.get(k) for k in columns} for m in metrics])
    training=[]
    for study,pattern in [('pilot','modules/full/summary.json'),('objective','modules/full/*/summary.json'),('rank','modules/full/*/summary.json'),('rank','modules/seed*/*/summary.json'),('controls','modules/*/*/summary.json'),('workload','modules/full/*/summary.json')]:
        for p in sorted(P[study].glob(pattern)):
            d=read(p)
            if 'history' not in d:continue
            name=str(p.parent.relative_to(P[study]/'modules'))
            epochs=d['history'];loss=[e['mean_batch_loss'] if 'mean_batch_loss' in e else e['loss_sum']/e['batches'] for e in epochs]
            sec=d.get('training_seconds',d.get('seconds'));gpus=d.get('world_size',1 if study=='pilot' else 2)
            params=d.get('trainable_parameters',32768000 if study=='pilot' else None)
            row=dict(study=study,variant=name,parameters=params,steps=d.get('optimizer_steps',sum(e.get('batches',0) for e in epochs)),epochs=len(epochs),seed=d.get('seed',42),gpus=gpus,training_seconds=sec,training_gpu_hours=sec*gpus/3600,epoch_losses=loss,source=str(p.relative_to(ROOT)))
            row['timing_scope']='fit_and_export' if study=='pilot' else 'training_loop'
            row['peak_cuda_bytes_rank0']=d.get('peak_cuda_bytes_rank0')
            training.append(row);provenance[str(p.relative_to(ROOT))]=digest(p)
    put(HERE/'results/training.json',training);csvfile(HERE/'results/training.csv',training)
    put(HERE/'provenance/measurements.json',provenance)
    for study in P:
        rows=[m for m in metrics if m['study']==study]
        lines=['| Cohort / target | Draft | Tokens | Seconds | Tok/s | Tau | vs native | vs AR |','|---|---|---:|---:|---:|---:|---:|---:|']
        for m in rows:
            tau=f'{m["tau"]:.4f}' if m['tau'] is not None else '—'
            lines.append(f'| {m["cohort"]} | {m["variant"]} | {m["tokens"]:,} | {m["seconds"]:.3f} | {m["tokens_per_second"]:.2f} | {tau} | {m["speedup_native"]:.4f}× | {m["speedup_AR"]:.4f}× |')
        lines+=['','Every row matches128/128 matching AR outputs. AR has no speculative acceptance statistic. Counts, draft-only means, acceptance rates, finish counts, allocation memory and setup times are in the machine-readable table. TTFT/TPOT were not recorded for these LoRA studies.','', '| Fit | Parameters | Steps | GPUs | Fit s | Fit GPU-h | Epoch-average loss |','|---|---:|---:|---:|---:|---:|---|']
        for t in training:
            if t['study']==study:lines.append(f'| {t["variant"]} | {t["parameters"]:,} | {t["steps"]} | {t["gpus"]} | {t["training_seconds"]:.3f} | {t["training_gpu_hours"]:.4f} | '+ ' → '.join(f'{x:.6f}' for x in t['epoch_losses'])+' |')
        (HERE/f'results/{study}.md').write_text('\n'.join(lines)+'\n')
    print(f'Verified {len(metrics)} final/control rows; indexed {len(training)} fits.')

def snapshot():
    selected={
      'pilot':['math_pipeline_r2.py','math_batches.py','sampling.py','modules.py','prepare_math.py'],
      'objective':['common.py','training.py','train_distributed.py','capture_r3.py','evaluate.py','report.py'],
      'rank':['common.py','model.py','train.py','train_r2.py','truncate.py','compress_more.py','compress_single.py','compress_body.py','seed_subspaces.py','prepare_confirmation.py','evaluate.py','evaluate_confirmation.py'],
      'controls':['common.py','model.py','train.py','generate.py','capture.py','evaluate.py','audit_data.py','analyze_math.py','prepare_subtitle.py'],
      'workload':['common.py','model.py','train.py','generate.py','capture.py','compress.py','evaluate_r2.py','position_metrics.py','format_metrics.py','analyze_completed.py','report_node06.py']}
    manifest={}
    for study,names in selected.items():
        for name in names:
            src=P[study]/name;assert src.exists(),src
            dst=HERE/'src'/study/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
            manifest[str(dst.relative_to(HERE))]={'origin':str(src.relative_to(ROOT)),'sha256':digest(src)}
    for name in ['benchmark_safe_r3.py','safe_benchmark_worker.py','lora_draft_sharing.py','resume_state.py','capture_runtime.py','math_metrics.py','sampling.py']:
        src=P['pilot']/name;dst=HERE/'src/runtime'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);manifest[str(dst.relative_to(HERE))]={'origin':str(src.relative_to(ROOT)),'sha256':digest(src)}
    for src,dstname in [(ROOT/'experiments/acceptance_metrics.py','acceptance_metrics.py'),(P['pilot']/'setup/safe_draft_runtime/sitecustomize.py','sitecustomize.py')]:
        dst=HERE/'src/runtime'/dstname;shutil.copy2(src,dst);manifest[str(dst.relative_to(HERE))]={'origin':str(src.relative_to(ROOT)),'sha256':digest(src)}
    for study,origin in P.items():
        dst=HERE/'artifacts'/study;dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():dst.symlink_to(Path('../../')/origin.name,target_is_directory=True)
        for name in ['contract.json','math_contract.json','subtitle/contract.json']:
            p=origin/'setup'/name
            if not p.exists():continue
            q=HERE/'provenance'/study/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
    put(HERE/'provenance/sources.json',manifest)
    print('Indexed',len(manifest),'method/runtime source snapshots.')

def verify():
    for file,x in read(HERE/'provenance/sources.json').items():assert digest(HERE/file)==x['sha256']==digest(ROOT/x['origin']),file
    for file,h in read(HERE/'provenance/measurements.json').items():assert digest(ROOT/file)==h,file
    print('All source and measurement hashes match.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['build','verify']);args=parser.parse_args()
    if args.action=='build':snapshot();build()
    verify()
