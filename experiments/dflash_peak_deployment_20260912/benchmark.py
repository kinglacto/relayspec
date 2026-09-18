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
  async with session.post(url+'/verifier_audit',json={'enabled':False}) as response:response.raise_for_status()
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
   end=time.perf_counter();first=first if first is not None else end
   assert route_meta['selected_domain']==row['domain'],'Router differs from audited frozen decision'
   return {**route_meta,'domain':row['domain'],'group_id':row['group_id'],'output_ids':ids,'text':''.join(text),'finish_reason':finish,'seconds':end-start,'ttft_seconds':first-start,'tpot_seconds':(end-first)/max(1,len(ids)-1)}
  # Mix all3 adapters across concurrency levels; warm graphs and kernel shapes.
  warmstart=time.perf_counter()
  warm_records=[]
  seen=set()
  for row in data['gate']:
   if row['domain'] not in seen:
    warm_records.append(await request(row,64));seen.add(row['domain'])
  for n in sorted(set([1, min(3,a.concurrency), a.concurrency])):
   warm_rows=[data['gate'][i%len(data['gate'])] for i in range(n)]
   warm_outputs=await asyncio.gather(*[request(row,64) for row in warm_rows])
   (R/'validation'/f'warm_raw_{policy}_{mode}_{a.tag}_c{a.concurrency}_{n}.json').write_text(json.dumps(warm_outputs,indent=2))
   warm_records+=warm_outputs
  if os.environ.get('SD_WARMUP_ALL_PREFILLS')=='1':
   # Cover every prompt-length/LoRA prefill specialization cheaply. Prefix
   # cache is reset below before timing, so no cached prompt work is credited.
   assert a.concurrency==1 and mode=='ar'
   prefill_outputs=[]
   for row in data['full']:
    prefill_outputs.append(await request(row,1))
   (R/'validation'/f'prefill_warm_{os.environ.get("SLURM_JOB_ID")}.json').write_text(json.dumps(prefill_outputs))
  (R/'validation'/f'warm_{os.environ["SD_TRIAL"]}_{mode}_{a.tag}.json').write_text(json.dumps(warm_records,indent=2))
  if a.tag=='gate' and mode in ['mapped','body']:
   async with session.post(url+'/kernel_check') as response:response.raise_for_status();kernel=await response.json();(R/'validation'/f'kernel_check_{policy}_{mode}.json').write_text(json.dumps(kernel,indent=2))
  if a.tag=='gate':
   for body in [{},{'text':'','max_tokens':1},{'text':'hello','max_tokens':0},{'text':123,'max_tokens':1}]:
    async with session.post(url+'/generate',json=body) as response:assert response.status==422
  warmseconds=time.perf_counter()-warmstart
  max_attempts=int(os.environ.get('SD_WARMUP_MAX_ATTEMPTS','2'));assert 2<=max_attempts<=5
  for attempt in range(max_attempts):
   rows=[data['gate'][i%len(data['gate'])] for i in range(max(len(data['gate']),a.concurrency))] if a.tag=='gate' else data['full']
   async with session.post(url+'/reset_prefix') as response:response.raise_for_status()
   sem=asyncio.Semaphore(a.concurrency);before=await stats();completed=[]
   async def limited(row):
    async with sem:
     out=await request(row);completed.append(out)
     print('DONE',mode,len(completed),len(rows),flush=True);return out
   start=time.perf_counter();outputs=await asyncio.gather(*[limited(row) for row in rows]);elapsed=time.perf_counter()-start;after=await stats()
   p=R/'measurements'/f"{os.environ['SD_TRIAL']}_{a.tag}_{policy}_{mode}_c{a.concurrency}.json";p.parent.mkdir(exist_ok=True)
   result={'complete':True,'trial':os.environ['SD_TRIAL'],'request_file':os.environ['SD_REQUEST_FILE'],'mode':mode,'route_policy':policy,'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'concurrency':a.concurrency,'rows':outputs,'elapsed_seconds':elapsed,'warmup_seconds':warmseconds,'before':before,'after':after,'output_agreement_checked':False,'output_length_validity_checked':False,'timing':'closed-loop concurrent loopback HTTP streaming; refill on completion; one AsyncLLM engine, target and drafter; latency excludes client semaphore wait, throughput includes workload drain'}
   result['jit_events_during_measurement']=after['jit'][0]['jit_events']-before['jit'][0]['jit_events']
   if a.tag=='full' and result['jit_events_during_measurement']:
    cold=R/'validation'/f"{os.environ['SD_TRIAL']}_cold_{policy}_{mode}_c{a.concurrency}_attempt{attempt}.json";cold.write_text(json.dumps(result,indent=2)+'\n')
    assert os.environ.get('SD_STOP_ON_COLD')!='1','Timed JIT: raw pass preserved; do not start another multi-hour pass in this allocation'
    assert attempt<max_attempts-1,'New JIT after bounded full workload warmup';continue
   result['performance_profile']=os.environ.get('SD_PERFORMANCE_PROFILE')
   p.write_text(json.dumps(result,indent=2)+'\n')
   if mode!='ar' and a.concurrency>=3:
    t0=before['worker'][0]['trace'];t1=after['worker'][0]['trace']
    result['mixed_steps']=t1['mixed_steps']-t0['mixed_steps']
    result['three_domain_steps']=t1['three_domain_steps']-t0['three_domain_steps']
    p.write_text(json.dumps(result,indent=2)+'\n')
   print('BENCHMARK_COMPLETE',mode,a.tag,a.concurrency,elapsed,flush=True)
   break
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--tag',choices=['gate','full'],required=True);p.add_argument('--concurrency',type=int,required=True);asyncio.run(main(p.parse_args()))
