"""Prepare exact selected missing records; never replace questions from caches.

Generation follows the existing vLLM rollout runner's sampling/batching contract.
LoRA activation uses vLLM's adapter path. Teacher capture follows each historical
cache: vLLM pooling for 4B LoRA, merged-PEFT SDPA for 8B LoRA, SDPA for transfer.
Cross-tokenizer capture calls the existing shared-prefix alignment implementation.
This integration is custom, not an upstream 'official' collector.
"""
import argparse,importlib.util,importlib.metadata,sys,time
from types import SimpleNamespace
from common import *
from evaluate import resolve_case

def setup(scope):
    cross=scope.startswith('T')
    args=(SimpleNamespace(pair=scope,size='4b',domain=None,task='math',method='mapped') if cross
          else SimpleNamespace(pair=None,size=scope[:2],domain=scope[3:],task=None,method='mapped'))
    c=resolve_case(args)
    name='cross_shared' if cross else scope
    selections=[read(HERE/'prompt_data'/f'{name}_subset{s}.json') for s in (43,44)]
    rows={r['group_id']:r for selection in selections for r in selection['rows']}
    inventories=[read(HERE/'cache_inventory'/f'{scope}_subset{s}.json') for s in (43,44)]
    for selected,inv in zip(selections,inventories):
        assert inv['selection_contract']==selected['contract']
    missing=set().union(*(set(inv['missing_ids']) for inv in inventories))
    assert missing<=rows.keys()
    return c,[rows[rid] for rid in sorted(missing)],selections

def main():
    p=argparse.ArgumentParser();p.add_argument('--scope',required=True,choices=['4b_math','4b_kicad','4b_nanocoder','8b_math','8b_codealpaca','T1','T2','T4'])
    p.add_argument('--stage',required=True,choices=['generate','capture']);p.add_argument('--preflight',action='store_true')
    p.add_argument('--reuse-preflight-rollouts',help='Explicit immutable earlier preflight folder; capture only, no generation')
    a=p.parse_args();execution_guard(a.preflight)
    if a.reuse_preflight_rollouts:assert a.preflight and a.stage=='capture'
    for variable,leaf in [('VLLM_CACHE_ROOT','vllm'),('TORCHINDUCTOR_CACHE_DIR','inductor'),('TRITON_CACHE_DIR','triton')]:
        os.environ[variable]=str(HERE/'runtime_cache'/'collection'/leaf)
    c,rows,selections=setup(a.scope)
    from transformers import AutoTokenizer,GenerationConfig
    tok=AutoTokenizer.from_pretrained(resolve(c['tokenizer']),local_files_only=True)
    prepared=[]
    for row in rows:
        ids=tok.apply_chat_template(row['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
        assert ids and len(ids)+4096<=8192,'Do not truncate source prompts silently'
        prepared.append(dict(id=row['group_id'],messages=row['messages'],prompt_token_ids=ids))
    artifacts=[resolve(c['target'])/'config.json',resolve(c['tokenizer'])/'tokenizer_config.json',
               resolve(c['draft'])/'config.json']
    if a.scope.startswith('T'):
        artifacts.append(ROOT/'experiments/dflash_phase2_20260913/configs'/f'{a.scope}.json')
    artifacts += [f for name in ['tokenizer.json','vocab.json','merges.txt','special_tokens_map.json']
                  if (f:=resolve(c['tokenizer'])/name).is_file()]
    for field in ['target','source_model']:
        if c.get(field):
            artifacts+=list(resolve(c[field]).glob('*.safetensors'))
            artifacts+=[f for name in ['config.json','model.safetensors.index.json'] if (f:=resolve(c[field])/name).is_file()]
    if c.get('adapter'):artifacts+=list(resolve(c['adapter']).glob('*.safetensors'))+[resolve(c['adapter'])/'adapter_config.json']
    artifacts.append(ROOT/'experiments/dflash_transformers_20260912/upstream/dflash/model.py')
    if a.scope.startswith('4b_'):
        artifacts += [ROOT/'experiments/dflash_lora_pilot_20260906'/name for name in ['capture_runtime.py','sampling.py']]
        artifacts.append(HERE/'capture_lora4b.py')
    if a.scope.startswith('T'):
        artifacts += [ROOT/f'experiments/{family}/sampling.py' for family in ['dflash_mse25_20260914','dflash_mse50_20260914']]
        artifacts.append(ROOT/'experiments/dflash_phase2_20260913/common.py')
    if a.scope=='T4':
        artifacts.append(ROOT/'experiments/dflash_phase2_20260913/t4/upstream/experiments/handoff_transfer/cross/alignment.py')
    pins={str(f):sha(f) for f in artifacts}
    contract=dict(scope=a.scope,case=c,selected=[s['contract'] for s in selections],artifacts=pins,
        missing_ids=[r['id'] for r in prepared],response_cap=4096,seed=42,code=sha(__file__),
        versions={name:importlib.metadata.version(name) for name in ['torch','transformers','vllm','peft']},
        generator='vLLM greedy BF16; TP1; 128 sequences; 8192 batch tokens; prefix cache disabled',
        capture_backend='canonical vLLM pooling/live LoRA' if a.scope.startswith('4b_') else 'Transformers SDPA/merged PEFT where applicable',
        deviation='Historical 8B rollout generation used merged-PEFT Transformers DFlash; new generation uses live vLLM LoRA. 4B capture restores original vLLM pooling path.')
    key=digest(contract)
    if not a.preflight:require_release(HERE/'validation'/f'collection_{a.scope}_{key}_release.json',key)
    folder=HERE/('preflight_collection' if a.preflight else 'collection')/a.scope/key
    folder.mkdir(parents=True,exist_ok=True)
    if a.preflight and prepared:
        assert len(prepared)>=4,'Four distinct missing questions required for collection preflight'
        ranked=sorted(prepared,key=lambda r:len(r['prompt_token_ids']))
        indices=sorted(set([0,len(ranked)//3,2*len(ranked)//3,len(ranked)-1]))
        prepared=[dict(ranked[i],cap=cap) for i,cap in zip(indices,[1,64,256,4096])]
    write(folder/'contract.json',contract)
    if a.reuse_preflight_rollouts:
        old=resolve(a.reuse_preflight_rollouts);old_contract=read(old/'contract.json')
        assert old_contract['scope']==a.scope and old_contract['selected']==contract['selected']
        # Evaluation/warmup locations are unused by training-data collection and
        # may be unset on another node. Every model/tokenizer/adapter/layer field
        # and generated question remains identical; record the metadata change.
        training_case=lambda case:{k:v for k,v in case.items() if k not in ['eval','warmup']}
        assert training_case(old_contract['case'])==training_case(contract['case'])
        assert old_contract['missing_ids']==contract['missing_ids']
        assert old_contract['versions']==contract['versions']
        for artifact,value in old_contract['artifacts'].items():assert contract['artifacts'][artifact]==value
        imports=[]
        for row in prepared:
            source=old/'rollouts'/f"{digest(row['id'])}.json";saved=read(source)
            assert saved['contract']==digest(old_contract) and saved['cap']==row['cap']
            assert saved['prompt_token_ids']==row['prompt_token_ids'] and saved['full_ids']==saved['prompt_token_ids']+saved['output_ids']
            saved.update(contract=key,original_rollout_contract=digest(old_contract),original_rollout_sha256=sha(source))
            write(folder/'rollouts'/source.name,saved)
            imports.append(dict(path=str(source),sha256=sha(source)))
        unused_case_changes={k:dict(old=old_contract['case'].get(k),new=contract['case'].get(k)) for k in ['eval','warmup'] if old_contract['case'].get(k)!=contract['case'].get(k)}
        write(folder/'rollout_import.json',dict(reason='Reuse unchanged generated IDs to check corrected capture only',sources=imports,unused_case_changes=unused_case_changes))
    if a.stage=='generate':
        pending=[]
        for row in prepared:
            path=folder/'rollouts'/f"{digest(row['id'])}.json"
            if path.exists():
                saved=read(path)
                assert saved['contract']==key and saved['prompt_token_ids']==row['prompt_token_ids']
                assert saved.get('cap',4096)==row.get('cap',4096)
            else:pending.append(row)
        if not pending:return
        from vllm import LLM,SamplingParams
        gc=GenerationConfig.from_pretrained(resolve(c['target']),local_files_only=True)
        stops=gc.eos_token_id;stops=stops if isinstance(stops,list) else [stops]
        assert all(isinstance(x,int) for x in stops)
        kwargs=dict(model=str(resolve(c['target'])),tokenizer=str(resolve(c['tokenizer'])),dtype='bfloat16',
            seed=42,tensor_parallel_size=1,enable_prefix_caching=False,max_num_seqs=128,
            max_num_batched_tokens=8192,max_model_len=8192,gpu_memory_utilization=.9,generation_config='vllm')
        lora=None
        if c.get('adapter'):
            from vllm.lora.request import LoRARequest
            cfg=read(resolve(c['adapter'])/'adapter_config.json')
            assert not cfg.get('modules_to_save'),'Unsupported target module replacement'
            kwargs.update(enable_lora=True,max_lora_rank=max(8,cfg['r']),max_loras=1,max_cpu_loras=1)
            lora=LoRARequest(a.scope,1,str(resolve(c['adapter'])))
        engine=LLM(**kwargs)
        for off in range(0,len(pending),128):
            batch=pending[off:off+128];params=[SamplingParams(temperature=0,top_p=1,top_k=-1,max_tokens=r.get('cap',4096),seed=42,stop_token_ids=stops) for r in batch]
            start=time.perf_counter();outputs=engine.generate([{'prompt_token_ids':r['prompt_token_ids']} for r in batch],params,lora_request=lora,use_tqdm=False)
            elapsed=time.perf_counter()-start;assert len(outputs)==len(batch)
            for row,result in zip(batch,outputs):
                assert list(result.prompt_token_ids)==row['prompt_token_ids'] and len(result.outputs)==1
                output=result.outputs[0];ids=list(output.token_ids);cap=row.get('cap',4096)
                assert 0<len(ids)<=cap and output.finish_reason in ['stop','length']
                if output.finish_reason=='length':assert len(ids)==cap
                write(folder/'rollouts'/f"{digest(row['id'])}.json",dict(**row,output_ids=ids,full_ids=row['prompt_token_ids']+ids,
                    finish_reason=output.finish_reason,stop_reason=output.stop_reason,contract=key,batch_seconds=elapsed))
            print(a.scope,'generated',off+len(batch),'/',len(pending),flush=True)
    else:
        capture(a,c,tok,prepared,folder,key)

def capture(a,c,tok,prepared,folder,key):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    cross=a.scope.startswith('T');records=[];skipped=[]
    cfg=read(ROOT/'experiments/dflash_phase2_20260913/configs'/f'{a.scope}.json') if cross else None
    sys.path.insert(0,str(ROOT/'experiments/dflash_transformers_20260912/upstream'))
    from dflash.model import extract_context_feature
    if cross:
        spec=importlib.util.spec_from_file_location('quarter_sampling',ROOT/'experiments/dflash_mse25_20260914/sampling.py')
        sampling=importlib.util.module_from_spec(spec);spec.loader.exec_module(sampling)
        spec=importlib.util.spec_from_file_location('historical_feature_contract',ROOT/'experiments/dflash_phase2_20260913/common.py')
        historical=importlib.util.module_from_spec(spec);spec.loader.exec_module(historical)
        source_tok=AutoTokenizer.from_pretrained(resolve(c['source_model']),local_files_only=True)
        if a.scope!='T4':assert tok.get_vocab()==source_tok.get_vocab()
    for selected in prepared:
        row=read(folder/'rollouts'/f"{digest(selected['id'])}.json");assert row['contract']==key and row['prompt_token_ids']==selected['prompt_token_ids']
        assert row['full_ids']==row['prompt_token_ids']+row['output_ids']
        if len(row['output_ids'])<2:
            assert a.preflight,'A selected training response cannot support the anchor contract'
            skipped.append(dict(id=row['id'],reason='Intentional one-token cap boundary check; not a fitting record'))
            continue
        if cross:
            full=row['full_ids'];pre=len(row['prompt_token_ids'])
            if a.scope=='T4':
                sys.path.insert(0,str(ROOT/'experiments/dflash_phase2_20260913/t4/upstream'))
                from experiments.handoff_transfer.cross.alignment import aligned_blocks
                aligned=aligned_blocks(full,1,source_tok,tok,candidate_positions=range(1,len(full)-1))
                population=sorted(aligned['blocks'],key=lambda b:b['target_anchor']);npre=sum(b['target_anchor']<pre for b in population)
                assert 0<npre<len(population),'No eligible aligned response endpoints; retain raw and investigate'
                indices=sampling.select_positions(historical.digest(full),npre,len(population),'prompt_response')
                row.update(target_positions=[population[i]['target_anchor'] for i in indices],source_positions=[population[i]['source_anchor'] for i in indices],source_ids=aligned['source_ids'])
            else:
                positions=sampling.select_positions(historical.digest(full),pre,len(full),'prompt_response')
                row.update(target_positions=positions,source_positions=positions,source_ids=full)
        records.append(row)
    if a.scope.startswith('4b_'):
        from capture_lora4b import capture_dense
        capture_dense(a.scope,c,records,folder,key)
        write(folder/'capture_summary.json',dict(complete=True,preflight=a.preflight,records=len(records),skipped=skipped,contract=key,manual_audit=False,backend='canonical vLLM pooling/live LoRA'))
        return
    for side in (['target','source'] if cross else ['target']):
        path=c['source_model'] if side=='source' else c['target']
        model=AutoModelForCausalLM.from_pretrained(resolve(path),dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
        if c.get('adapter'):model=PeftModel.from_pretrained(model,resolve(c['adapter']),is_trainable=False).merge_and_unload().eval()
        layers=cfg[side+'_layers'] if cross else read(resolve(c['draft'])/'config.json')['dflash_config']['target_layer_ids']
        with torch.inference_mode():
            for row in records:
                dest=folder/'features'/f"{digest(row['id'])}_{side}.pt"
                if dest.exists():
                    saved=torch.load(dest,weights_only=True,mmap=True,map_location='cpu')
                    assert saved['fingerprint']==key
                    continue
                ids=row['source_ids'] if side=='source' else row['full_ids']
                output=model.model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False,output_hidden_states=True,return_dict=True)
                if cross:
                    positions=row[side+'_positions'];h=torch.cat([output.hidden_states[i+1][0,positions] for i in layers],-1).cpu().contiguous()
                    payload=dict(id=row['id'],features=h,positions=positions,fingerprint=key)
                else:
                    h=extract_context_feature(output.hidden_states,layers)[0].cpu().contiguous()
                    payload=dict(rows=[dict(group_id=row['id'],prompt_token_ids=row['prompt_token_ids'],output_ids=row['output_ids'],full_ids=ids)],features=[h],fingerprint=key)
                assert torch.isfinite(h).all();dest.parent.mkdir(parents=True,exist_ok=True)
                tmp=dest.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(dest);del output,h,payload
        del model;torch.cuda.empty_cache()
    write(folder/'capture_summary.json',dict(complete=True,preflight=a.preflight,records=len(records),skipped=skipped,contract=key,manual_audit=False))

if __name__=='__main__':main()
