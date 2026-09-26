"""Resolve existing canonical artifacts and saved cohorts for E5; CPU only.

Single-adapter cases use the saved folded drafter, not a routing bank. All
decoding remains vLLM. Source E/H ownership and LoRA isolation reuse the existing
audited runtime extensions. Missing assets are recorded, never substituted.
"""
import argparse,sys
from types import SimpleNamespace
from common import *
from matrix import matrix
from evaluate import resolve_case

def tensor(model,key):
    from safetensors import safe_open
    index=read(model/'model.safetensors.index.json') if (model/'model.safetensors.index.json').exists() else None
    paths=[model/index['weight_map'][key]] if index else list(model.glob('*.safetensors'))
    for path in paths:
        with safe_open(path,framework='pt') as f:
            if key in f.keys():return f.get_tensor(key)
    raise KeyError((str(model),key))

def transfer_export(pair,c):
    import torch
    from safetensors.torch import load_file,save_file
    ck=(ROOT/'experiments/dflash_phase2_20260913/runs/T1_mse25_n16384_e3_lr0.001' if pair=='T1'
        else ROOT/'experiments/dflash_phase2_remaining_20260915/artifacts'/pair/'fit')
    assert read(ck/'summary.json')['complete']
    src=resolve(c['draft']);model=resolve(c['source_model']);dst=HERE/'serving_exports'/pair
    checkpoint=ck/'export/overrides.safetensors';key=sha(checkpoint)
    if (dst/'provenance.json').exists():
        assert read(dst/'provenance.json')['checkpoint_sha']==key
        return dst
    params={}
    for p in src.glob('*.safetensors'):params.update(load_file(str(p)))
    overrides=load_file(str(checkpoint));assert set(overrides)=={'fc.weight'};params.update(overrides)
    params['embed_tokens.weight']=tensor(model,'model.embed_tokens.weight')
    params['lm_head.weight']=(params['embed_tokens.weight'].clone() if read(model/'config.json').get('tie_word_embeddings') else tensor(model,'lm_head.weight'))
    cfg=read(src/'config.json');cfg.update(architectures=['Phase2DFlash'],target_hidden_size=read(resolve(c['target'])/'config.json')['hidden_size'],tie_word_embeddings=False,block_size=16)
    cfg.setdefault('dflash_config',{})['target_layer_ids']=c['layers']
    assert params['fc.weight'].shape[1]==5*cfg['target_hidden_size']
    dst.mkdir(parents=True,exist_ok=True);index={};size=0
    for i,g in enumerate([{'fc.weight':params.pop('fc.weight')},{'embed_tokens.weight':params.pop('embed_tokens.weight')},{'lm_head.weight':params.pop('lm_head.weight')},params]):
        filename=f'weights-{i}.safetensors'
        save_file({k:v.contiguous() for k,v in g.items()},str(dst/filename))
        for k,v in g.items():index[k]=filename;size+=v.numel()*v.element_size()
    write(dst/'model.safetensors.index.json',dict(metadata=dict(total_size=size),weight_map=index));write(dst/'config.json',cfg)
    write(dst/'provenance.json',dict(checkpoint_sha=key,checkpoint=str(checkpoint),
        export_recipe='Exact existing Phase2 serving export: folded fc plus frozen source E/H and drafter',
        files={p.name:sha(p) for p in dst.glob('*.safetensors')}))
    return dst

def lora_export(weights, original, tag):
    """Package an existing full folded state with its unchanged native config."""
    from safetensors import safe_open
    assert weights.is_file(), str(weights)
    native={}
    for path in original.glob('*.safetensors'):
        with safe_open(path,framework='pt') as f:
            native.update({k:f.get_slice(k).get_shape() for k in f.keys()})
    with safe_open(weights,framework='pt') as f:
        saved={k:f.get_slice(k).get_shape() for k in f.keys()}
    assert native and saved==native,'Folded LoRA drafter must contain the full unchanged-shape state'
    dst=HERE/'serving_exports'/tag;dst.mkdir(parents=True,exist_ok=True)
    output=dst/'model.safetensors'
    if output.is_symlink():assert output.resolve()==weights.resolve()
    elif output.exists():raise RuntimeError(f'Refusing to replace existing export: {output}')
    else:output.symlink_to(weights.resolve())
    write(dst/'config.json',read(original/'config.json'))
    write(dst/'provenance.json',dict(weights=str(weights),weights_sha=sha(weights),
        config_source=str(original/'config.json'),config_sha=sha(original/'config.json'),
        operation='Unchanged canonical folded weights; native config copied; no refit'))
    return dst

def main():
    p=argparse.ArgumentParser();p.add_argument('--node',choices=['node08','node09'],required=True);a=p.parse_args()
    from transformers import AutoTokenizer,GenerationConfig
    rows=[];hashes={};cases={}
    for e in matrix()['evaluations']:
        if e['stage']!='E5':continue
        node='node09' if e.get('size')=='4b' or e.get('pair')=='T4' else 'node08'
        if node!=a.node:continue
        try:
            args=SimpleNamespace(pair=e.get('pair'),size=e.get('size','4b'),domain=e.get('domain'),task=e['workload'],method=e['method'])
            c=resolve_case(args)
            assert c['target'], 'Target model configuration unresolved'
            target=resolve(c['target']);assert (target/'config.json').is_file(),str(target/'config.json')
            tokenkey=c['tokenizer']
            if tokenkey not in cases:cases[tokenkey]=AutoTokenizer.from_pretrained(resolve(tokenkey),local_files_only=True)
            tok=cases[tokenkey]
            def requests(path):
                out=[]
                for r in read(resolve(path)):
                    ids=r.get('prompt_token_ids') or tok.apply_chat_template(r['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
                    out.append(dict(id=r.get('group_id',r.get('id')),input_ids=ids))
                return out
            req=requests(c['eval']);warm=requests(c['warmup'])[:2]
            assert len(req)==128 and len({r['id'] for r in req})==128
            assert not {r['id'] for r in req}&{r['id'] for r in warm}
            kw=dict(model=str(target),dtype='bfloat16',tensor_parallel_size=1,max_model_len=32768,
                max_num_seqs=32,max_num_batched_tokens=32768,gpu_memory_utilization=.8,enable_prefix_caching=True,
                attention_config={'backend':'FLASH_ATTN'},seed=0,generation_config='vllm',async_scheduling=None,
                enforce_eager=False,disable_log_stats=False,compilation_config={'mode':3})
            artifacts=[target/'config.json',resolve(c['eval']),resolve(c['warmup'])]+list(target.glob('*.safetensors'))
            if (target/'model.safetensors.index.json').exists():artifacts.append(target/'model.safetensors.index.json')
            family='cross' if e.get('pair') else 'lora';lora=None
            if family=='lora':
                adapter=resolve(c['adapter']);ac=read(adapter/'adapter_config.json')
                assert not set(ac.get('modules_to_save') or [])&{'embed_tokens','lm_head'}
                kw.update(enable_lora=True,max_lora_rank=max(8,ac['r']),max_loras=1,max_cpu_loras=1,worker_extension_cls='safe_benchmark_worker.SafeWorker')
                kw.update(max_num_seqs=12,max_num_batched_tokens=8192)
                lora=dict(name=e['domain'],path=str(adapter));artifacts += [adapter/'adapter_config.json',adapter/'adapter_model.safetensors']
                monitor,stats='sd_install_monitor','sd_stats'
            else:
                kw['worker_extension_cls']='vllm_runtime.Phase2Worker';monitor,stats='phase2_monitor','phase2_stats'
            if e['method']!='ar':
                draft=resolve(c['draft'])
                if e['method']=='mapped':
                    if family=='cross':draft=transfer_export(e['pair'],c)
                    else:
                        weights=(resolve(read(ROOT/'experiments/dflash_ready_20260913/setup/qwen8b.json')['mapper_exports'][e['domain']])
                                 if e['size']=='8b' else ROOT/'experiments/dflash_auf32_20260912/exports'/f"{e['domain']}_maps_full"/'maps_full/model.safetensors')
                        draft=lora_export(weights,draft,f"{e['size']}_{e['domain']}")
                assert (draft/'config.json').exists(),str(draft)
                artifacts += [draft/'config.json']+list(draft.glob('*.safetensors'))
                kw['speculative_config']=dict(method='dflash',model=str(draft),num_speculative_tokens=15,disable_padded_drafter_batch=False)
            stop=GenerationConfig.from_pretrained(target,local_files_only=True).eos_token_id or tok.eos_token_id
            stop=[stop] if isinstance(stop,int) else list(stop)
            old=ROOT/'experiments/dflash_phase2_20260913';runtime=ROOT/'experiments/dflash_lora/src/runtime'
            env=dict(VLLM_BATCH_INVARIANT='0',VLLM_USE_V2_MODEL_RUNNER='1' if e.get('pair')=='T4' else '0',VLLM_NO_USAGE_STATS='1',
                     VLLM_CACHE_ROOT=str(HERE/'runtime_cache/vllm'),TORCHINDUCTOR_CACHE_DIR=str(HERE/'runtime_cache/inductor'),
                     EXPANSION_VLLM_FAMILY=family,EXPANSION_VLLM_METHOD=e['method'],CROSS_BRIDGE='0',
                     PYTHONPATH=os.pathsep.join(map(str,[HERE/'e5_bootstrap',runtime,old,old/'t4/upstream',ROOT/'experiments/dflash_transformers_20260912/upstream'])))
            if e.get('pair')=='T4':
                env.update(EXPANSION_T4_BOOTSTRAP=str(ROOT/'experiments/dflash_phase2_optimized_20260915/inference/t4_bootstrap/sitecustomize.py'),PHASE2_VLLM_TRANSFER='1')
                if e['method']=='mapped':env.update(CROSS_BRIDGE='1',CROSS_SOURCE_TOKENIZER=str(resolve(c['source_model'])),CROSS_TARGET_TOKENIZER=str(target))
            for f in artifacts:
                if str(f) not in hashes:hashes[str(f)]=sha(f)
            conf=dict(cell=e,clients=1,temperature=0,output_cap=e['cap'],requests=req,warmup=warm,engine_args=kw,
                audited_batch_budget=kw['max_num_batched_tokens'],artifact_sha256={str(f):hashes[str(f)] for f in artifacts},stop_token_ids=stop,
                lora=lora,monitor_rpc=monitor,stats_rpc=stats,environment=env,
                deviations=['Single-adapter engine with fixed folded drafter; no mixture router or fusion bank',
                            '32768 context capacity for the enlarged output caps; preserve family batch budgets (LoRA 8192, cross 32768)',
                            'Direct AsyncLLM request timing; no loopback HTTP client'],passed_gpu_preflight=False)
            write(HERE/'resolved'/f"{e['id']}.json",conf);rows.append(dict(id=e['id'],status='resolved_not_gpu_released'))
        except (OSError,AssertionError,TypeError) as exc:
            rows.append(dict(id=e['id'],status='dependency_missing',error=str(exc)))
    write(HERE/'validation'/f'e5_config_inventory_{a.node}.json',dict(rows=rows,full_launch_authorized=False))
    from collections import Counter
    print(a.node,dict(Counter(r['status'] for r in rows)),flush=True)

if __name__=='__main__':main()
