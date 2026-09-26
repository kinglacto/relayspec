"""E5 single-request evaluation using explicit, audited vLLM engine configurations.

The configuration must point to the existing validated export/worker/bootstrap for
its family. Never substitute a standard same-width drafter for a transfer export.
All configuration, revisions, prompt tokens and checkpoint hashes belong in it.
"""
import argparse,asyncio,importlib.metadata,time,uuid,sys
from common import *

async def run(a,session):
    execution_guard(preflight=a.preflight)
    c=read(resolve(a.config));assert c['output_cap'] in [8192,16384]
    assert c['clients']==1 and c['temperature']==0
    assert len(c['requests'])==128 and len({r['id'] for r in c['requests']})==128
    assert c['warmup'] and not ({r['id'] for r in c['warmup']} & {r['id'] for r in c['requests']})
    assert c['engine_args']['dtype']=='bfloat16'
    assert c['engine_args']['tensor_parallel_size']==1
    assert max(len(r['input_ids']) for r in c['requests'])+c['output_cap']+16<=c['engine_args']['max_model_len']
    # The selected recipe uses compiler mode 3, not the obsolete mode-0 transfer run.
    assert c['engine_args']['compilation_config']['mode']==3
    assert c['engine_args']['max_num_batched_tokens']==c['audited_batch_budget']
    verified=session.setdefault('verified_artifacts',{})
    for path,value in c['artifact_sha256'].items():
        file=resolve(path);stat=file.stat();stamp=(value,stat.st_size,stat.st_mtime_ns,stat.st_ino)
        if verified.get(str(file))!=stamp:
            assert sha(file)==value,path
            verified[str(file)]=stamp
    contract=digest(dict(config=c,code=source_hashes()))
    if not a.preflight:require_release(HERE/'validation'/f'vllm_{contract}_release.json',contract)
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    # Saved counters provide accepted/verification totals. This is the historical logger.
    import importlib.util
    if 'logger' not in session:
        spec=importlib.util.spec_from_file_location('expansion_counters',ROOT/'experiments/dflash_phase2_20260913/counters.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        session['logger']=module.CounterLogger
    CounterLogger=session['logger']
    kw=dict(c['engine_args']);kw['model']=str(resolve(kw['model']))
    if 'speculative_config' in kw:
        kw['speculative_config']=dict(kw['speculative_config'])
        kw['speculative_config']['model']=str(resolve(kw['speculative_config']['model']))
    engine_key=digest(dict(kw=kw,lora=c.get('lora'),environment=c['environment']))
    if 'engine' not in session:
        engine=AsyncLLM.from_engine_args(AsyncEngineArgs(**kw),stat_loggers=[CounterLogger])
        session.update(engine=engine,engine_key=engine_key,lora_request=None)
        if c.get('lora'):
            from vllm.lora.request import LoRARequest
            assert kw['enable_lora']
            lora_request=LoRARequest(c['lora']['name'],1,str(resolve(c['lora']['path'])))
            await engine.add_lora(lora_request)
            await engine.pin_lora(1)
            session['lora_request']=lora_request
        await engine.collective_rpc(c['monitor_rpc'])
        if c.get('lora') and 'speculative_config' in kw:
            await engine.collective_rpc('sd_assert_sharing')
    else:assert session['engine_key']==engine_key,'Engine reuse requires identical model/runtime contracts'
    engine=session['engine'];lora_request=session['lora_request']
    async def stats():return await engine.collective_rpc(c['stats_rpc'])
    async def one(row,cap):
        params=SamplingParams(temperature=0,top_p=1,top_k=-1,seed=0,max_tokens=cap,
                              stop_token_ids=c['stop_token_ids'],output_kind=RequestOutputKind.DELTA)
        request=uuid.uuid4().hex;ids=[];first=None;finish=None
        t0=time.perf_counter()
        try:
            async for result in engine.generate({'prompt_token_ids':row['input_ids']},params,request,lora_request=lora_request):
                output=result.outputs[0]
                if output.token_ids and first is None:first=time.perf_counter()-t0
                ids.extend(output.token_ids);finish=output.finish_reason
        finally:await engine.abort(request)
        seconds=time.perf_counter()-t0
        assert ids and finish is not None
        return dict(id=row['id'],input_ids=row['input_ids'],output_ids=ids,seconds=seconds,
                    ttft=first,finish_reason=finish,cap=cap)
    dest=HERE/('preflight_vllm' if a.preflight else 'vllm')/(contract+'.json')
    result=read(dest) if dest.exists() else dict(contract=c,key=contract,rows=[],complete=False)
    assert result['key']==contract
    try:
        if result['complete']:
            if not result.get('timing_valid'):
                raise RuntimeError('Saved interval contains JIT compilation; it is not a valid resumable result.')
            return
        if result['rows']:
            covered=[rid for w in result.get('counter_windows',[]) for rid in w['prompt_ids']]
            assert len(covered)==len(set(covered))==len(result['rows'])
            assert set(covered)=={r['id'] for r in result['rows']},'Partial output lacks corresponding counters; do not silently resume it'
            assert all('jit_events' in r for r in result['rows'])
        for row in c['warmup']:await one(row,64)
        # LoRA prefill kernels specialize on input shapes. Warm the lengths that
        # this cohort will exercise, using only the independent warmup tokens.
        # Synthetic shape probes are not scientific evaluation responses.
        shape_rows=c['requests']
        if a.preflight:
            ordered=sorted(shape_rows,key=lambda r:len(r['input_ids']))
            shape_rows=[ordered[i] for i in [0,42,84,127]]
        warm_ids=c['warmup'][0]['input_ids']
        for length in sorted({len(row['input_ids']) for row in shape_rows}):
            tokens=(warm_ids*((length+len(warm_ids)-1)//len(warm_ids)))[:length]
            for cap in ([1,16,64] if a.preflight else [64]):
                # A cache hit would bypass the very prefill shape being warmed.
                await engine.reset_prefix_cache()
                await one(dict(id=f'warmup_shape_{length}_{cap}',input_ids=tokens),cap)
        await engine.reset_prefix_cache()
        before=await stats();cohort_count_before=dict(CounterLogger.totals)
        assert before and all('L40S' in w.get('device_name',w.get('device','')) for w in before), 'Matched E5 hardware contract requires L40S'
        requests=c['requests']
        if a.preflight:
            ordered=sorted(requests,key=lambda r:len(r['input_ids']))
            # Bounded validity check: short/cap-boundary cases plus one real full-cap request.
            requests=[dict(ordered[i],preflight_cap=cap) for i,cap in zip([0,42,84,127],[1,16,64,c['output_cap']])]
        done={r['id'] for r in result['rows']}
        for row in requests:
            if row['id'] in done:continue
            prior=await stats();count_before=dict(CounterLogger.totals)
            measured=await one(row,row.get('preflight_cap',c['output_cap']))
            current=await stats();count_after=dict(CounterLogger.totals)
            measured['jit_events']=sum(r['jit_events'] for r in current)-sum(r['jit_events'] for r in prior)
            # Save counters and output atomically for the same request. A stopped
            # process must not resume old rows whose acceptance totals were lost.
            result.setdefault('counter_windows',[]).append(dict(before=count_before,after=count_after,prompt_ids=[row['id']]))
            result['rows'].append(measured);write(dest,result)
        await asyncio.sleep(1)
        after=await stats();jit=sum(r['jit_events'] for r in after)-sum(r['jit_events'] for r in before)
        cohort_count_after=dict(CounterLogger.totals)
        new_windows=[w for w in result.get('counter_windows',[]) if not set(w['prompt_ids'])&done]
        for name in ['num_drafts','num_accepted_tokens']:
            accumulated=sum(w['after'].get(name,0)-w['before'].get(name,0) for w in new_windows)
            assert accumulated==cohort_count_after.get(name,0)-cohort_count_before.get(name,0), 'Delayed counter updates outside request windows'
        total_jit=max(jit,sum(r['jit_events'] for r in result['rows']))
        result.update(complete=True,timing_valid=total_jit==0,jit_events=total_jit,worker_before=before,worker_after=after,
                      versions={x:importlib.metadata.version(x) for x in ['torch','vllm','transformers']},
                      timer='per request, engine generation through final output; warmup and reset excluded')
        write(dest,result)
        if total_jit:raise RuntimeError('Compilation contaminated measured interval; retained raw, timing invalid.')
    finally:pass  # The group owner closes its engine once all compatible cohorts finish.

async def run_group(args):
    session={}
    try:
        for path in args.config:
            await run(argparse.Namespace(config=path,preflight=args.preflight),session)
    finally:
        if 'engine' in session:session['engine'].shutdown()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True,nargs='+');p.add_argument('--preflight',action='store_true')
    args=p.parse_args();execution_guard(preflight=args.preflight)
    config=read(resolve(args.config[0]));environment=config['environment']
    assert all(read(resolve(path))['environment']==environment for path in args.config)
    boot=digest(environment)
    if os.environ.get('EXPANSION_BOOTSTRAPPED')!=boot:
        # sitecustomize must run before vLLM imports, including spawned GPU workers.
        env={**os.environ,**environment,'EXPANSION_BOOTSTRAPPED':boot}
        os.execve(sys.executable,[sys.executable,*sys.argv],env)
    asyncio.run(run_group(args))
