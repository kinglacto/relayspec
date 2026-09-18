"""Keep Phase2 performance tables grouped and descending by native throughput."""
import json,re
from pathlib import Path
R=Path(__file__).resolve().parent

def cells(line):return [x.strip() for x in line.strip().strip('|').split('|')]
def number(value):
 m=re.search(r'[-+]?\d+(?:\.\d+)?',value)
 return float(m[0]) if m else float('-inf')

def format_report(text):
 baselines={}
 for task in ('math','gsm','code','chat'):
  d=json.loads((R/'results/node08/dflash_phase2_20260913/measurements'/f'T1_native_{task}_part0.json').read_text())
  baselines[task]=sum(len(r['output_ids'])/r['seconds'] for r in d['rows'])/128
 lines=text.splitlines();out=[];i=0;probe_task='math'
 while i<len(lines):
  line=lines[i]
  if 'Only complete 128-prompt Code cohorts' in line:probe_task='code'
  if 'Only complete 128-prompt Math cohorts' in line:probe_task='math'
  if not line.startswith('|'):
   out.append(line);i+=1;continue
  block=[]
  while i<len(lines) and lines[i].startswith('|'):block.append(lines[i]);i+=1
  if len(block)<3:out+=block;continue
  h=cells(block[0]);rows=[cells(x) for x in block[2:]]
  assert all(len(x)==len(h) for x in rows),(h,rows)
  # Preserve causal-control columns; expose native TPS alongside them for ordering.
  if 'Intervention' in h and 'Mean TPS' in h:
   idx=h.index('Mean TPS');h.insert(idx+1,'× native (TPS)')
   for r in rows:r.insert(idx+1,f'{number(r[idx])/baselines[probe_task]:.4f}')
  indices=[j for j,v in enumerate(h) if 'native' in v.lower() and ('×' in v or 'gain' in v.lower()) and 'latency' not in v.lower()]
  if indices:
   score=next((j for j in indices if 'Geomean' in h[j]),indices[0])
   group=next((h.index(k) for k in ['Pair/task','Task','Workload','Domain','Clients'] if k in h),None)
   groups={}
   def group_key(r):
    if group is None:return ('',)
    v=r[group]
    # Same task name does not make base-target T1 and LoRA-target cohorts comparable.
    family='LoRA' if 'Fit' in h and r[h.index('Fit')].startswith('lora_') else 'T1' if 'Fit' in h else ''
    key=(family,v)
    if key not in groups:groups[key]=len(groups)
    return key
   for r in rows:group_key(r)
   rows.sort(key=lambda r:(groups.get(group_key(r),0),-number(r[score])))
  out+=['| '+' | '.join(h)+' |','| '+' | '.join(['---']*len(h))+' |']
  out+=['| '+' | '.join(r)+' |' for r in rows]
 return '\n'.join(out)+'\n'
