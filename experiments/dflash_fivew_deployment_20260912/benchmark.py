"""Closed-loop concurrent HTTP load; exact active-target reference comparison."""
import asyncio,aiohttp,json,time,os,argparse
from pathlib import Path
R=Path(__file__).resolve().parent
async def main(a):
 (R/'validation').mkdir(exist_ok=True)
 data=json.loads((R/'setup'/os.environ['SD_REQUEST_FILE']).read_text());url='http://127.0.0.1:'+os.environ['SD_PORT'];mode=os.environ['SD_BATCH_MODE'];policy=os.environ['SD_ROUTE_MODE']
 async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2400)) as session:
  for attempt in range(1200):
   try:
    async with session.get(url+'/health') as response:
     if response.status==200:
      health=await response.json();assert health['mode']==mode and health['route_mode']==policy;break
   except aiohttp.ClientError:pass
   await asyncio.sleep(1)
  else:raise RuntimeError('Server startup timeout')
  optimized=os.environ.get('SD_PERFORMANCE_PROFILE')=='optimized'
  async with session.post(url+'/verifier_audit',json={'enabled':a.tag=='gate'}) as response:response.raise_for_status()
  async def stats():
   async with session.get(url+'/stats') as response:response.raise_for_status();return await response.json()
  async def request(row,cap=None):
   start=time.perf_counter();first=None;ids=[];text=[];finish=None;route_meta={}
   payload={'text':row['text'],'max_tokens':cap or row['max_tokens']}
   if policy=='oracle':payload['domain']=row['domain']
   async with session.post(url+'/generate',json=payload) as response:
    response.raise_for_status()
    async for line in response.content:
     obj=json.loads(line)
     if 'selected_domain' in obj:route_meta={k:obj[k] for k in ['selected_domain','route_probabilities','route_seconds','render_seconds']}
     if obj['ids'] and first is None:first=time.perf_counter()
     ids+=obj['ids'];text.append(obj['text']);finish=obj['finish_reason'] or finish
   end=time.perf_counter();assert first is not None and finish in ['stop','length']
   assert route_meta['selected_domain']==row['domain'],'Router differs from audited frozen decision'
   return {**route_meta,'domain':row['domain'],'group_id':row['group_id'],'output_ids':ids,'text':''.join(text),'finish_reason':finish,'seconds':end-start,'ttft_seconds':first-start,'tpot_seconds':(end-first)/max(1,len(ids)-1)}
  # Mix all3 adapters across concurrency levels; warm graphs and kernel shapes.
  warmstart=time.perf_counter()
  warm_records=[]
  for n in [3,6,12]:
   warm_rows=[data['gate'][i%len(data['gate'])] for i in range(n)]
   warm_outputs=await asyncio.gather(*[request(row,64) for row in warm_rows])
   (R/'validation'/f'warm_raw_{policy}_{mode}_{a.tag}_{n}.json').write_text(json.dumps(warm_outputs,indent=2))
   for row,out in zip(warm_rows,warm_outputs):
    if not optimized:assert out['output_ids']==row['reference_ids'][:64],('Warmup token disagreement',row['group_id'])
    expected_finish='length' if len(row['reference_ids'])>64 else row['reference_finish']
    if not optimized:assert out['finish_reason']==expected_finish,('Warmup finish disagreement',row['group_id'])
   warm_records+=warm_outputs
  (R/'validation'/f'warm_{os.environ["SD_TRIAL"]}_{mode}_{a.tag}.json').write_text(json.dumps(warm_records,indent=2))
  if a.tag=='gate' and mode in ['mapped','body']:
   async with session.post(url+'/kernel_check') as response:response.raise_for_status();kernel=await response.json();(R/'validation'/f'kernel_check_{policy}_{mode}.json').write_text(json.dumps(kernel,indent=2))
  if a.tag=='gate':
   for body in [{},{'text':'','max_tokens':1},{'text':'hello','max_tokens':0},{'text':123,'max_tokens':1}]:
    async with session.post(url+'/generate',json=body) as response:assert response.status==422
  warmseconds=time.perf_counter()-warmstart
  max_attempts=int(os.environ.get('SD_WARMUP_MAX_ATTEMPTS','2'));assert 2<=max_attempts<=5
  for attempt in range(max_attempts):
   rows=(data['gate']+(data['gate'][:3] if a.concurrency==12 else [])) if a.tag=='gate' else data['full']
   sem=asyncio.Semaphore(a.concurrency);before=await stats();completed=[]
   async def limited(row):
    async with sem:
     out=await request(row);completed.append(out)
     print('DONE',mode,len(completed),len(rows),flush=True);return out
   start=time.perf_counter();outputs=await asyncio.gather(*[limited(row) for row in rows]);elapsed=time.perf_counter()-start;after=await stats()
   diffs=[]
   for row,out in zip(rows,outputs):
    if (row['reference_ids'],row['reference_finish'])!=(out['output_ids'],out['finish_reason']):diffs.append({'domain':row['domain'],'group_id':row['group_id']})
   p=R/'measurements'/f"{os.environ['SD_TRIAL']}_{a.tag}_{policy}_{mode}_c{a.concurrency}.json";p.parent.mkdir(exist_ok=True)
   result={'complete':True,'trial':os.environ['SD_TRIAL'],'request_file':os.environ['SD_REQUEST_FILE'],'mode':mode,'route_policy':policy,'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'concurrency':a.concurrency,'rows':outputs,'elapsed_seconds':elapsed,'warmup_seconds':warmseconds,'before':before,'after':after,'disagreements':diffs,'timing':'closed-loop concurrent loopback HTTP streaming; refill on completion; one AsyncLLM engine, target and drafter; latency excludes client semaphore wait, throughput includes workload drain'}
   result['jit_events_during_measurement']=after['jit'][0]['jit_events']-before['jit'][0]['jit_events']
   if a.tag=='full' and result['jit_events_during_measurement']:
    cold=R/'validation'/f"{os.environ['SD_TRIAL']}_cold_{policy}_{mode}_c{a.concurrency}_attempt{attempt}.json";cold.write_text(json.dumps(result,indent=2)+'\n')
    if not optimized:assert not diffs,('Token disagreement',diffs)
    assert attempt<max_attempts-1,'New JIT after bounded full workload warmup';continue
   result['performance_profile']=os.environ.get('SD_PERFORMANCE_PROFILE');result['exact_reference_agreement']=not diffs
   p.write_text(json.dumps(result,indent=2)+'\n')
   if not optimized:assert not diffs,('Token disagreement',diffs)
   if mode!='ar':
    t0=before['worker'][0]['trace'];t1=after['worker'][0]['trace'];assert t1['mixed_steps']>t0['mixed_steps']
    if len(set(r['domain'] for r in rows))==3:assert t1['three_domain_steps']>t0['three_domain_steps']
   print('BENCHMARK_COMPLETE',mode,a.tag,a.concurrency,elapsed,flush=True)
   break
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--tag',choices=['gate','full'],required=True);p.add_argument('--concurrency',type=int,required=True);asyncio.run(main(p.parse_args()))
