"""CPU-only audit of existing selected cache records, never of new fitted results.

Small mode covers every cache format before a complete read-only inventory audit.
Full approval still requires human review of the saved report. Missing records
are not replaced and this script cannot release generation or fitting.
"""
import argparse,importlib.util,time
from types import SimpleNamespace
from common import *
from evaluate import resolve_case

def dense_record(row,h,item,prompt,width,torch):
    assert row['group_id']==item['id']
    assert row['prompt_token_ids']==prompt
    assert row['full_ids'][:len(prompt)]==prompt
    if 'output_ids' in row:assert row['full_ids']==prompt+row['output_ids']
    assert h.shape==(len(row['full_ids']),width) and h.dtype==torch.bfloat16
    assert item['length']==min(len(row['full_ids']),len(prompt)+4096)>len(prompt)+1
    assert item['prompt_hash']==digest(prompt)

def main():
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');a=p.parse_args()
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(2);assert not torch.cuda.is_available()
    node=os.environ['SLURMD_NODENAME'];scopes=['4b_math','4b_nanocoder','8b_math','8b_codealpaca','T1','T2'] if node=='node08' else ['4b_kicad','T4']
    spec=importlib.util.spec_from_file_location('historical_cache_contract',ROOT/'experiments/dflash_phase2_20260913/common.py')
    historical=importlib.util.module_from_spec(spec);spec.loader.exec_module(historical)
    spec=importlib.util.spec_from_file_location('historical_quarter',ROOT/'experiments/dflash_mse25_20260914/sampling.py')
    quarter=importlib.util.module_from_spec(spec);spec.loader.exec_module(quarter)
    report=dict(node=node,job_id=os.environ['SLURM_JOB_ID'],preflight=a.preflight,gpus=0,scopes=[],complete=False)
    report_path=HERE/'validation'/f"cache_reuse_{report['job_id']}.json"
    for scope in scopes:
        started=time.monotonic();cross=scope.startswith('T');name='cross_shared' if cross else scope
        selections={s:read(HERE/'prompt_data'/f'{name}_subset{s}.json') for s in (43,44)}
        questions={r['group_id']:r for x in selections.values() for r in x['rows']}
        inventories={s:read(HERE/'cache_inventory'/f'{scope}_subset{s}.json') for s in (43,44)}
        candidates={rid:choices[0] for x in inventories.values() for rid,choices in x['candidates'].items()}
        ids=sorted(candidates)
        if a.preflight:ids=[ids[k] for k in sorted({0,len(ids)//3,2*len(ids)//3,len(ids)-1})]
        case=resolve_case(SimpleNamespace(pair=scope if cross else None,size='4b' if cross else scope[:2],domain=None if cross else scope[3:],task='math',method='mapped'))
        tokpath=resolve(case['tokenizer'])
        tok=AutoTokenizer.from_pretrained(tokpath,local_files_only=True) if (tokpath/'tokenizer_config.json').exists() else None
        if not cross:assert tok is not None
        result=dict(scope=scope,checked_records=0,candidate_union=len(candidates),errors=[],approved_records={},
                    inventory_sha256={str(s):sha(HERE/'cache_inventory'/f'{scope}_subset{s}.json') for s in (43,44)},
                    audited_files={},preflight=a.preflight,manual_audit=False,full_gpu_release=False)
        parent=None;cfg=None;parent_rows=None
        if cross:
            cfg=read(ROOT/'experiments/dflash_phase2_20260913/configs'/f'{scope}.json')
            original=read(ROOT/'experiments/dflash_phase2_remaining_20260915/prompts.json')
            original=original['rows'] if isinstance(original,dict) else original
            original={r['id']:r for r in original}
            if scope!='T1':
                f=ROOT/'experiments/dflash_phase2_remaining_20260915/artifacts'/scope/'features/manifest.json'
                parent=read(f);assert parent['complete'];parent_rows={r['id']:r for r in parent['rows']}
                result['parent_manifest_sha256']=sha(f);result['inherited_fingerprint']=parent['fingerprint']
                release=f.parent.parent/'validation/capture_release.json'
                result['historical_release']=read(release) if release.exists() else None
        groups={}
        for rid in ids:
            item=candidates[rid];path=item.get('path',item.get('paired_path',item.get('target_path')))
            groups.setdefault(path,[]).append(rid)
        for pathname,rids in groups.items():
            path=resolve(pathname);payload=torch.load(path,mmap=True,weights_only=True,map_location='cpu')
            meta_path=path.with_suffix('.json');meta=read(meta_path) if meta_path.exists() else None
            stamp=dict(bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns)
            if meta is not None:
                stamp['sidecar_sha256']=sha(meta_path)
                if 'sha256' in meta:
                    assert sha(path)==meta['sha256'],'Feature checksum mismatch: '+str(path)
                    assert path.stat().st_size==meta['bytes'];stamp['verified_feature_sha256']=meta['sha256']
            result['audited_files'][str(path.relative_to(ROOT))]=stamp
            for rid in rids:
                try:
                    item=candidates[rid];q=questions[rid]
                    prompt=tok.apply_chat_template(q['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False) if tok else None
                    if not cross:
                        row=payload['rows'][item['row']];h=payload['features'][item['row']]
                        dense_record(row,h,item,prompt,12800 if scope.startswith('4b') else 20480,torch)
                        assert torch.isfinite(h).all()
                        assert meta is not None
                        if scope.startswith('8b'):
                            assert meta['group_id']==rid and resolve(meta['adapter'])==resolve(case['adapter'])
                            assert meta['cap']==4096 and meta['layer_ids']==[1,9,17,25,33]
                            assert meta['token_sha256']==digest(row['full_ids']) and meta['feature_shape']==list(h.shape)
                        else:
                            assert isinstance(payload['rollout_sha256'],str) and len(payload['rollout_sha256'])==64
                            if 'source_sha256' in meta:assert meta['source_sha256']==payload['rollout_sha256']
                            if scope!='4b_math':assert meta['target']==scope[3:]+'_lora'
                    else:
                        assert q['messages']==original[rid]['messages'],'Source question changed'
                        if scope=='T1':
                            r=payload;assert r['id']==rid and r['contract_sha256']==historical.revision(cfg)
                            assert r['segment']=='prompt_response' and r['fraction']==.5 and r['seed']==42
                            assert r['previous_source_relative_error']==0
                            if prompt is not None:assert r['prompt_length']==len(prompt)
                            expected=quarter.select_positions(r['token_hash'],r['prompt_length'],r['sequence_length'],'prompt_response')
                            assert set(expected)<=set(r['positions'])
                            x,y=r['paired_target'],r['paired_source'];assert len(x)==len(y)==len(r['positions'])
                        else:
                            r=parent_rows[rid];source=torch.load(resolve(item['source_path']),mmap=True,weights_only=True,map_location='cpu')
                            assert payload['id']==source['id']==rid
                            assert payload['fingerprint']==source['fingerprint']==parent['fingerprint']
                            assert payload['positions']==r['target_positions'] and source['positions']==r['source_positions']
                            assert r['token_hash']==historical.digest(r['target_ids'])
                            if prompt is not None:assert r['target_ids'][:r['prompt_length']]==prompt
                            if scope=='T2':
                                expected=quarter.select_positions(r['token_hash'],r['prompt_length'],len(r['target_ids']),'prompt_response')
                                assert expected==payload['positions']==source['positions'] and r['target_ids']==r['source_ids']
                            x,y=payload['features'],source['features'];assert len(x)==len(y)==len(r['target_positions'])
                        assert x.shape[1]==5*cfg['target_width_expected'] and y.shape[1]==5*cfg['source_width_expected']
                        assert x.dtype==y.dtype==torch.bfloat16 and torch.isfinite(x).all() and torch.isfinite(y).all()
                    result['approved_records'][rid]=item;result['checked_records']+=1
                except (AssertionError,KeyError,ValueError) as error:
                    result['errors'].append(dict(id=rid,path=pathname,error=str(error)))
            del payload
        result['passed']=not result['errors'] and result['checked_records']==len(ids)
        result['seconds']=time.monotonic()-started
        result['qualification']='Historical source lineage plus exact ID/prompt/tensor checks. T4 alignment is inherited from its saved parent manifest; missing target assets are still a separate dependency. No new data or GPU execution released.'
        out=HERE/'validation'/f"cache_reuse_{scope}_{'preflight' if a.preflight else 'full'}.json"
        write(out,result);report['scopes'].append(dict(scope=scope,path=str(out),passed=result['passed'],checked=result['checked_records'],errors=result['errors'],seconds=result['seconds']));write(report_path,report)
        print(scope,result['passed'],result['checked_records'],result['seconds'],flush=True)
    report['complete']=True;write(report_path,report)
    assert all(r['passed'] for r in report['scopes']),'Preserved discrepancies require investigation; no approval issued'

if __name__=='__main__':main()
