"""Deterministic illustrative first-failure cases; no semantic quality labels."""
from pathlib import Path
import json
from transformers import AutoTokenizer
R=Path(__file__).resolve().parent;O=R.parent/'dflash_nanocoder_20260909';tok=AutoTokenizer.from_pretrained(O/'adapter',local_files_only=True);raw=json.loads((R/'results/probe_original.json').read_text());source={x['group_id']:x for x in json.loads((R/'setup/probe_rows.json').read_text())};out={k:[] for k in ['persistent_first_failure','extended_prefix','earlier_failure']}
for r in raw['rows']:
 for n,m in zip(r['conditions']['0.0']['anchors'],r['conditions']['1.0']['anchors']):
  nlen=sum(n['prefix_match']);mlen=sum(m['prefix_match']);valid=sum(n['valid'])
  if mlen>nlen:key='extended_prefix';j=nlen
  elif mlen<nlen:key='earlier_failure';j=mlen
  elif nlen<valid:key='persistent_first_failure';j=nlen
  else:continue
  if len(out[key])>=3:continue
  ids=source[r['group_id']]['full_ids'];idx=n['anchor']+1+j
  out[key].append({'group_id':r['group_id'],'anchor':n['anchor'],'proposal_position':j+1,'native_prefix_length':nlen,'mapped_prefix_length':mlen,'target_continuation_context':tok.decode(ids[max(n['anchor']-12,0):idx+8]),'target_token':tok.decode([n['label_ids'][j]]),'native_token':tok.decode([n['prediction_ids'][j]]),'mapped_token':tok.decode([m['prediction_ids'][j]])})
(R/'results/first_failure_examples.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
