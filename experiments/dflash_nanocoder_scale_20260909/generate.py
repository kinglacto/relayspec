from runtime import *
import os,argparse,time
os.environ['SD_ROLLOUT']='1';os.environ['SD_LONG']='1'
from vllm import SamplingParams
import benchmark_safe_r3 as b
p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=4);p.add_argument('--subworker',type=int,default=0);p.add_argument('--subworkers',type=int,default=1);p.add_argument('--gate',action='store_true');a=p.parse_args()
data=json.loads((R/'setup/train.json').read_text());O=R.parent/'dflash_nanocoder_20260909';old={x['group_id']:x for f in (O/'rollouts/full').glob('*.json') for x in json.loads(f.read_text())['rows']}
if a.gate:
 selected=set(json.loads((R/'setup/long_gate.json').read_text())['source_ids']);gate_rows=[x for x in data if x['group_id'] in selected];assert len(gate_rows)==32
 # Include newly added source prompts with mixed lengths, without changing full ordering.
 data=gate_rows+data[4096:4128]
blocks=[];pending=[];tag='long_gate' if a.gate else 'expanded'
for start in range(0,len(data),32):
 if not a.gate and (start//32%a.workers!=a.worker or (start//32//a.workers)%a.subworkers!=a.subworker):continue
 dst=R/f'rollouts/{tag}/{start:05}.json'
 if dst.exists():continue
 rows=data[start:start+32];blocks.append((dst,rows))
 pending.extend(x for x in rows if x['group_id'] not in old or old[x['group_id']]['finish_reason']=='length')
if not blocks:raise SystemExit(0)
engine=llm();t=time.perf_counter()
from stream_persist import run
new=run(engine,pending,old,request);seconds=time.perf_counter()-t
for dst,rows in blocks:put(dst,{'rows':[new[x['group_id']] if x['group_id'] in new else old[x['group_id']] for x in rows]})
put(R/f'validation/generation_{tag}_{a.worker}_{a.subworker}.json',{'seconds':seconds,'generated_count':len(new),'response_tokens':sum(len(x['output_ids']) for x in new.values()),'prefix_agreement':True,'cap':16384})
print('GENERATION_DONE',tag,len(new),seconds)
