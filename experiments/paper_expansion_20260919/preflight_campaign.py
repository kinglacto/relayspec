"""One bounded two-GPU allocation; every fit gets its own two-step check.

Uses real records within each locked subset, never synthetic replacement data.
These small manifests cannot release or start full fitting.
"""
import argparse,subprocess,sys,time,traceback,signal
from common import *
from matrix import matrix

def node_root(node):
    if node == os.environ.get('SLURMD_NODENAME'):return ROOT
    return Path('/scratch')/node/'yashas.kotre/spec_decode'

def lora_manifest(size,domain,seed):
    import torch
    scope=f'{size}_{domain}'
    selection=read(HERE/'prompt_data'/f'{scope}_subset{seed}.json')
    selected={r['group_id'] for r in selection['rows']}
    if size=='8b':folder=node_root('node08')/'experiments/dflash_qwen8b_20260913/features'/domain
    elif domain=='kicad':folder=node_root('node09')/'experiments/dflash_decay32_20260912/features/kicad'
    else:folder=node_root('node08')/'experiments/dflash_decay32_20260912/features'/domain
    items=[]
    for path in sorted(folder.glob('*.pt')):
        s=torch.load(path,mmap=True,weights_only=True,map_location='cpu')
        for i,r in enumerate(s['rows']):
            if r['group_id'] not in selected:continue
            n=min(len(r['full_ids']),len(r['prompt_token_ids'])+4096)
            if n<=len(r['prompt_token_ids'])+1:continue
            assert s['features'][i].shape[0]>=n
            items.append(dict(id=r['group_id'],path=str(path),row=i,length=n))
        if len(items)>=64:break
    unique={r['id']:r for r in items};ordered=sorted(unique.values(),key=lambda r:r['length'])
    assert len(ordered)>=16,(scope,seed,len(ordered))
    items=ordered[:8]+ordered[-8:]
    m=dict(size=size,domain=domain,subset_seed=seed,presentations=16,response_cap=4096,
           items=items,preflight_only=True,selected_prompt_contract=selection['contract'],
           selection_scope='short/long among first >=64 available selected records; not full dataset coverage')
    m['contract']=digest(m);path=HERE/'preflight_manifests'/f'{scope}_subset{seed}.json';write(path,m)
    return path

def cross_manifest(pair,seed):
    import torch
    selection=read(HERE/'prompt_data'/f'cross_shared_subset{seed}.json')
    ids={r['group_id'] for r in selection['rows']};items=[]
    if pair=='T1':
        # Different studies keep their half-coverage T1 cache under different roots.
        folders=[node_root('node08')/'experiments/dflash_mse50_20260914/cache/prompt_response/T1']
        for folder in folders:
            for path in sorted(folder.glob('*.pt')):
                d=torch.load(path,mmap=True,weights_only=True,map_location='cpu')
                if d.get('id') in ids:items.append(dict(id=d['id'],paired_path=str(path)))
                if len(items)>=16:break
            if len(items)>=16:break
    else:
        folder=node_root('node08' if pair=='T2' else 'node09')/'experiments/dflash_phase2_remaining_20260915/artifacts'/pair/'features'
        for path in sorted(folder.glob('*_target.pt')):
            d=torch.load(path,mmap=True,weights_only=True,map_location='cpu')
            rid=d.get('id')
            if rid in ids:
                source=path.with_name(path.name.replace('_target.pt','_source.pt'))
                assert source.exists()
                items.append(dict(id=rid,target_path=str(path),source_path=str(source),fraction=.25,segment='prompt_response'))
            if len(items)>=16:break
    assert len(items)==16,(pair,len(items))
    m=dict(pair=pair,subset_seed=seed,fraction=.25,items=items,preflight_only=True,
           selected_prompt_contract=selection['contract'])
    path=HERE/'preflight_manifests'/f'{pair}_subset{seed}.json';write(path,m);return path

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--only',help='Comma-separated fit IDs for an explicit retry; default: all local fits')
    parser.add_argument('--solves',action='store_true',help='Also run each local closed-form baseline check')
    args=parser.parse_args()
    execution_guard(preflight=True)
    import torch
    assert torch.cuda.device_count()==2,'Campaign requires exactly two allocated GPUs'
    report=HERE/'validation'/f"campaign_{os.environ['SLURM_JOB_ID']}.json"
    state=dict(job_id=os.environ['SLURM_JOB_ID'],fits=[],solves=[],complete=False)
    selected=set(args.only.split(',')) if args.only else None
    if selected:assert selected <= {f['id'] for f in matrix()['fits']}
    manifests={};failures={}
    for f in matrix()['fits']:
        if selected is not None and f['id'] not in selected:continue
        scope_node='node09' if f.get('domain')=='kicad' or f.get('pair')=='T4' else 'node08'
        if scope_node!=os.environ.get('SLURMD_NODENAME'):
            state['fits'].append(dict(id=f['id'],status='deferred_other_node',required_node=scope_node));continue
        key=(f['family'],f.get('size'),f.get('domain',f.get('pair')),f['subset_seed'])
        try:
            if key not in manifests and key not in failures:
                manifests[key]=lora_manifest(f['size'],f['domain'],f['subset_seed']) if f['family']=='lora' else cross_manifest(f['pair'],f['subset_seed'])
            if key in failures:raise RuntimeError(failures[key])
        except Exception as exc:
            failures[key]=traceback.format_exc();state['fits'].append(dict(id=f['id'],status='dependency_missing',error=failures[key]));write(report,state);continue
        command=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(HERE/('fit_lora.py' if f['family']=='lora' else 'fit_cross.py')),'--manifest',str(manifests[key]),'--preflight']
        if f['family']=='lora':command+=['--size',f['size'],'--kind',f['kind']]
        log=HERE/'validation/logs'/f"{f['id']}_{state['job_id']}.log";log.parent.mkdir(exist_ok=True)
        started=time.time();print('START',f['id'],flush=True)
        with log.open('w') as out:
            process=subprocess.Popen(command,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
            try:code=process.wait(timeout=600)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
                code=124
        state['fits'].append(dict(id=f['id'],status='process_ok_pending_audit' if code==0 else 'failed',exit_code=code,seconds=time.time()-started,log=str(log)))
        write(report,state);print('END',f['id'],code,flush=True)
    if args.solves:
        for pair in (['T4'] if os.environ.get('SLURMD_NODENAME')=='node09' else ['T1','T2']):
            try:
                manifest=cross_manifest(pair,43)
                log=HERE/'validation/logs'/f"{pair}_weighted_ls_{state['job_id']}.log"
                print('START SOLVE',pair,flush=True);started=time.time()
                with log.open('w') as out:
                    proc=subprocess.Popen([sys.executable,str(HERE/'regression.py'),'--manifest',str(manifest),'--preflight'],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
                    try:code=proc.wait(timeout=1200)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL);proc.wait();code=124
                state['solves'].append(dict(pair=pair,status='process_ok_pending_audit' if code==0 else 'failed',exit_code=code,seconds=time.time()-started,log=str(log)))
            except Exception:
                state['solves'].append(dict(pair=pair,status='dependency_missing',error=traceback.format_exc()))
            write(report,state)
    state['complete']=True;write(report,state)

if __name__=='__main__':main()
