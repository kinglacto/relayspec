"""Audit native small outputs and duplicate-request isolation; AR remains deferred."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from contract import *
from transformers import AutoTokenizer
pair=sys.argv[1];c=config(pair);tok=AutoTokenizer.from_pretrained(resolve(c['target_model']),local_files_only=True);fp=fingerprint(pair);vocab_size=len(tok)
for task in TASKS:
 tf=read(run(pair)/f'preflight_standalone/native_{task}.json');vv=read(run(pair)/f'preflight_serving/native_{task}_c16.json')
 assert tf['complete'] and tf['fingerprint']==fp and len(tf['rows'])==8
 assert vv['complete'] and vv['timing_valid'] and vv['jit_events']==0 and vv['fingerprint']==fp and len(vv['rows'])==16
 orig={r['id']:r for r in read(resolve(c['eval'][task]))};byid={r['id']:r for r in tf['rows']};seen={};cross=0
 for r in tf['rows']+vv['rows']:
  rid=r['id'].split(':gate:')[0];assert r['input_ids']==orig[rid]['prompt_token_ids'];assert 0<len(r['output_ids'])<=r['cap'] and all(0<=x<vocab_size for x in r['output_ids'])
 for r in vv['rows']:
  rid=r['id'].split(':gate:')[0];key=(rid,r['cap'])
  if key in seen:assert seen[key]==r['output_ids'],'Duplicate request isolation mismatch'
  seen[key]=r['output_ids'];cross+=r['output_ids']==byid[rid]['output_ids']
 print(task,'TF/vLLM exact',cross,'/16; duplicate requests exact8/8')
 for i in [0,1,7]:
  r=tf['rows'][i];txt=tok.decode(r['output_ids']);print('TF sample',task,r['cap'],len(r['output_ids']),repr(txt[:140]),repr(txt[-60:]))
print('Native structural checks pass; this does not certify AR parity or cross-engine timing equivalence.')
