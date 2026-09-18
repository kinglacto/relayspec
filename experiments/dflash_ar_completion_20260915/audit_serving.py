"""Read-only AR preflight checks and representative output inspection; run on execution node."""
import sys,json
from pathlib import Path
sys.path.insert(0,'/tmp/yashas.kotre/spec_decode/experiments/dflash_phase2_optimized_20260915')
from contract import *
pair=sys.argv[1];cells=[]
for t in TASKS:
 for n in clients(pair):
  d=read(run(pair)/'preflight_serving'/f'ar_{t}_c{n}.json')
  assert d['complete'] and d['timing_valid'] and d['jit_events']==0
  assert d['fingerprint']==fingerprint(pair)
  assert len(d['rows'])==max(8,n)
  assert 'max_num_batched_tokens=32768' in d['before']['scheduler']
  for r in d['rows']:
   assert r['input_ids'] and 0<len(r['output_ids'])<=r['cap'] and r['seconds']>0
   assert r['finish_reason'] in ['stop','length'],r['finish_reason']
  cells.append(dict(task=t,clients=n,rows=len(d['rows']),finish_reasons=sorted(set(r['finish_reason'] for r in d['rows'])),versions=d['before']['versions']))
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(resolve(config(pair)['target_model']),local_files_only=True)
samples=[]
for t in TASKS:
 d=read(run(pair)/'preflight_serving'/f'ar_{t}_c{clients(pair)[0]}.json')
 r=max(d['rows'],key=lambda r:len(r['output_ids']));samples.append(dict(task=t,prompt=tok.decode(r['input_ids'])[-350:],output=tok.decode(r['output_ids'])[:500]))
print(json.dumps(dict(pair=pair,cells=cells,samples=samples,fingerprint=fingerprint(pair)),indent=2))
