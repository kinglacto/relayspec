"""Pinned Transformers DFlash, explicit sampler/seed/cap and immutable resume keys.

Uses saved prompt contracts. Historical benchmark files are never overwritten.
T4 stochastic release is deliberately unavailable until its completed-run sampler
has been located and audited; no greedy substitution is permitted.
"""
import argparse,importlib.util,importlib.metadata,sys,time
from types import SimpleNamespace
from common import *

def resolve_case(a):
    if a.pair:
        c=read(ROOT/'experiments/dflash_phase2_20260913/configs'/f'{a.pair}.json')
        assert a.task in c['eval']
        return dict(target=c['target_model'],adapter=None,tokenizer=c['target_model'],
                    draft=c['native_draft'] if a.method=='native' else c['source_draft'],
                    source_model=c['source_model'],layers=c['native_layers'] if a.method=='native' else c['target_layers'],
                    eval=c['eval'][a.task],warmup=c['warmup'],pair=a.pair)
    if a.size=='8b':
        c=read(ROOT/'experiments/dflash_ready_20260913/setup/qwen8b.json')
        return dict(target=c['pair']+'/target',draft=c['pair']+'/draft',adapter=c['adapters'][a.domain],
                    tokenizer=c['tokenizers'][a.domain],eval=c['data_setup']+f'/{a.domain}_eval.json',
                    warmup=c['data_setup']+f'/{a.domain}_train.json')
    pair='model_staging/dflash_qwen3_4b'
    adapter={'math':'model_staging/qwen3_4b_math_lora_20260906/math_grpo',
             'kicad':'experiments/dflash_kicad_mechanism_20260908/adapter',
             'nanocoder':'experiments/dflash_nanocoder_20260909/adapter'}[a.domain]
    return dict(target=pair+'/target',draft=pair+'/draft',adapter=adapter,
                tokenizer=adapter if a.domain=='nanocoder' else pair+'/target',
                eval=f'experiments/dflash_auf32_20260912/setup/{a.domain}_eval.json',
                warmup=f'experiments/dflash_auf32_20260912/setup/{a.domain}_train.json')

def asset_pins(case):
    """Hash actual local weights/tokenizer contracts before any GPU load/timer."""
    artifacts=set()
    for role in ['target','draft','source_model','adapter','tokenizer']:
        if not case.get(role):continue
        directory=resolve(case[role])
        assert directory.is_dir(),f'Missing {role}: {directory}'
        for pattern in ['*.safetensors','*.bin','*.model','*.json','*.txt','*.jinja']:
            artifacts.update(p for p in directory.glob(pattern) if p.is_file())
    return {str(p):sha(p) for p in sorted(artifacts)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--pair',choices=['T1','T2','T4']);p.add_argument('--task',choices=['math','gsm','code','chat'])
    p.add_argument('--size',choices=['4b','8b'],default='4b');p.add_argument('--domain',choices=['math','kicad','nanocoder','codealpaca'])
    p.add_argument('--method',choices=['ar','native','mapped'],required=True);p.add_argument('--checkpoint')
    p.add_argument('--temperature',type=float,choices=[0.,1.],default=0.);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--cap',type=int,choices=[2048],default=2048);p.add_argument('--preflight',action='store_true')
    p.add_argument('--timing-pass',type=int,choices=[0,1,2],default=0)
    p.add_argument('--timing-smoke',action='store_true',help='Bounded repeat plumbing: four prompts capped at 1/16/32/64')
    p.add_argument('--preflight-case',help='Pinned relocated canonical case; bounded checks only')
    p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1)
    p.add_argument('--profile-bridge',action='store_true');p.add_argument('--trace-prompts',type=int,default=0)
    p.add_argument('--trace-only',action='store_true',help='Separate length-stratified diagnostic subset; never headline timings')
    a=p.parse_args();assert (a.pair is not None) != (a.domain is not None)
    assert not a.timing_smoke or a.preflight
    assert not a.preflight_case or a.preflight
    execution_guard(preflight=a.preflight)
    assert (a.method=='mapped') == bool(a.checkpoint)
    assert 0<=a.worker<a.workers
    if a.pair=='T4' and a.method=='mapped' and a.temperature:
        raise RuntimeError('T4 sampled bridge unresolved: reconcile original completed sampler first.')
    if a.profile_bridge:assert a.pair=='T4' and a.method=='mapped'
    if a.trace_only:assert a.profile_bridge and 0<a.trace_prompts<=8
    c=read(resolve(a.preflight_case))['case'] if a.preflight_case else resolve_case(a)
    rows=read(resolve(c['eval']));assert len(rows)==128
    upstream=ROOT/'experiments/dflash_transformers_20260912/upstream'
    contract=dict(case=c,eval_sha=sha(resolve(c['eval'])),cap=a.cap,temperature=a.temperature,
                  seed=a.seed,sampling_seed_policy='seed reset for each prompt, same across fits',
                  timing_pass=a.timing_pass,timing_smoke=a.timing_smoke,
                  timer_contract='cuda-synchronized generation only; prompt tokenize/copy/RNG setup outside; output CPU conversion outside',
                  top_p=1,top_k=0,precision='bfloat16',attention='sdpa',method=a.method,
                  checkpoint_sha=sha(resolve(a.checkpoint)) if a.checkpoint else None,
                  target_config_sha=sha(resolve(c['target'])/'config.json'),
                  draft_config_sha=sha(resolve(c['draft'])/'config.json'),
                  upstream_sha=sha(upstream/'dflash/model.py'),code=source_hashes(),
                  profile_bridge=a.profile_bridge,trace_prompts=a.trace_prompts,trace_only=a.trace_only,
                  bridge_generator_sha=sha(ROOT/'experiments/dflash_phase2_20260913/t4/generation.py') if a.pair=='T4' else None,
                  warmup_sha=sha(resolve(c['warmup'])),engine='transformers',
                  artifact_sha256=asset_pins(c),
                  versions={name:importlib.metadata.version(name) for name in ['torch','transformers','peft','safetensors']})
    key=digest(contract)
    if not a.preflight:require_release(HERE/'validation'/f'eval_{key}_release.json',key)
    if a.trace_only:
        ordered=sorted(rows,key=lambda r:len(json.dumps(r)))
        rows=[ordered[round(i*127/max(1,a.trace_prompts-1))] for i in range(a.trace_prompts)]
    elif a.preflight:
        rows=sorted(rows,key=lambda r:len(json.dumps(r)))
        rows=[rows[i] for i in ([0,42,84,127] if a.timing_smoke else [0,18,36,54,72,90,108,127])]
    rows=rows[a.worker::a.workers]
    dest=HERE/('preflight_eval' if a.preflight else 'evaluations')/key/f'part{a.worker}.json'
    result=read(dest) if dest.exists() else dict(contract=contract,key=key,rows=[],complete=False,
                                               worker=a.worker,workers=a.workers,preflight=a.preflight)
    assert result['key']==key and result['workers']==a.workers
    if result['complete']:return
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from safetensors.torch import load_file
    sys.path.insert(0,str(upstream))
    from dflash.model import DFlashDraftModel,dflash_generate
    from dflash.benchmark import stop_token_ids
    torch.manual_seed(a.seed);torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    target=AutoModelForCausalLM.from_pretrained(resolve(c['target']),dtype=torch.bfloat16,
                                              attn_implementation='sdpa',local_files_only=True).cuda().eval()
    if c.get('adapter'):
        from peft import PeftModel
        target=PeftModel.from_pretrained(target,resolve(c['adapter']),is_trainable=False).merge_and_unload().eval()
    tok=AutoTokenizer.from_pretrained(resolve(c['tokenizer']),local_files_only=True)
    stops=stop_token_ids(target,tok);wrapped=target;extra={};generate=dflash_generate
    if a.method=='ar':draft=SimpleNamespace(config=target.config,block_size=1,mask_token_id=0)
    else:
        draft=DFlashDraftModel.from_pretrained(resolve(c['draft']),dtype=torch.bfloat16,
                                              attn_implementation='sdpa',local_files_only=True).cuda().eval()
        if a.method=='mapped':
            weights=load_file(str(resolve(a.checkpoint)))
            if a.pair:
                w=weights['fc.weight'];draft.fc=torch.nn.Linear(w.shape[1],w.shape[0],bias=False,device='cuda',dtype=torch.bfloat16)
            _,unexpected=draft.load_state_dict(weights,strict=False);assert not unexpected
        if a.pair:
            draft.target_layer_ids=c['layers']
            if a.method=='mapped':
                # Reuse the existing source embedding/head facade without changing target logits.
                del sys.modules['common']
                old=ROOT/'experiments/dflash_phase2_20260913';sys.path.insert(0,str(old))
                from runtime import TargetFacade
                from assets import embeddings_head
                e,h=embeddings_head(resolve(c['source_model']));wrapped=TargetFacade(target,e,h)
                if a.pair=='T4':
                    sys.path.insert(0,str(old/'t4'))
                    spec=importlib.util.spec_from_file_location('expansion_bridge',old/'t4/generation.py')
                    bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)
                    generate=bridge.cross_generate
                    if a.trace_prompts:
                        from bridge_profile import instrument_generator
                        generate,_=instrument_generator(bridge)
                    extra=dict(source_tokenizer=AutoTokenizer.from_pretrained(resolve(c['source_model']),local_files_only=True),target_tokenizer=tok)
                    if a.profile_bridge:
                        from bridge_profile import TokenizerProfiler
                        profiler=TokenizerProfiler()
                        extra={k:profiler.wrap(v,k) for k,v in extra.items()}
    bs=1 if a.method=='ar' else 16
    def ids(row):
        return row.get('prompt_token_ids') or tok.apply_chat_template(row['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
    def call(row,cap):
        torch.manual_seed(a.seed)
        return generate(draft,wrapped,torch.tensor([ids(row)],device='cuda'),cap,stops,
                        a.temperature,1.,0,block_size=bs,return_stats=True,**extra)
    warm=read(resolve(c['warmup']))[:2]
    assert warm
    for row in warm:call(row,64)
    done={r['id'] for r in result['rows']}
    for j,row in enumerate(rows):
        rid=row.get('group_id',row.get('id'));assert rid is not None
        if rid in done:continue
        cap=([1,16,32,64] if a.timing_smoke else [1,16,64,64,64,64,64,2048])[j] if a.preflight else a.cap
        prompt_ids=ids(row)
        input_tensor=torch.tensor([prompt_ids],device='cuda')
        torch.manual_seed(a.seed)
        if a.profile_bridge:profiler.reset()
        trace=None
        if j<a.trace_prompts:
            trace=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])
            trace.__enter__()
        torch.cuda.synchronize();start=time.perf_counter()
        stats=generate(draft,wrapped,input_tensor,cap,stops,a.temperature,1.,0,block_size=bs,return_stats=True,**extra)
        torch.cuda.synchronize();seconds=time.perf_counter()-start
        if trace:
            trace.__exit__(None,None,None);dest.parent.mkdir(parents=True,exist_ok=True)
            trace.export_chrome_trace(str(dest.parent/f'trace_{a.worker}_{j}.json'))
        output=stats.output_ids[0,len(prompt_ids):].tolist()
        item=dict(id=rid,input_ids=prompt_ids,output_ids=output,text=tok.decode(output,skip_special_tokens=True),
                  seconds=seconds,cap=cap,finish_reason='stop' if output and output[-1] in stops else 'length',
                  acceptance_lengths=stats.acceptance_lengths,ttft=stats.time_to_first_token,
                  timing_usable=trace is None,trace_instrumented=trace is not None)
        if a.profile_bridge:item['tokenizer_cpu']=profiler.result()
        result['rows'].append(item);write(dest,result);print('EVAL',rid,seconds,len(output),flush=True)
    result.update(complete=True,peak_cuda_bytes=torch.cuda.max_memory_allocated(),gpu_name=torch.cuda.get_device_name(),job_id=os.getenv('SLURM_JOB_ID'))
    write(dest,result)

if __name__=='__main__':main()
