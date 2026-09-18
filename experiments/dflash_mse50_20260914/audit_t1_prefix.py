"""Validate completed prefix caches before releasing their training stages."""
import argparse, hashlib, json, math
from pathlib import Path
import torch
from sampling import select_positions
p=argparse.ArgumentParser();p.add_argument('--examples',type=int,required=True);a=p.parse_args()
root=Path(__file__).resolve().parent
rows=json.loads(Path('/home/yashas.kotre/spec_decode/phase2_shared_audit/T1/cohort.json').read_text())['rows']
total=0
for i,r in enumerate(rows[:a.examples],1):
 key=hashlib.sha256(json.dumps(r['id'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
 d=torch.load(root/'cache/prompt_response/T1'/f'{key}.pt',weights_only=True,mmap=True)
 assert d['id']==r['id'] and d['token_hash']==r['token_hash']
 assert d['previous_source_relative_error']==0
 assert d['fraction']==.5 and d['segment']=='prompt_response'
 positions=select_positions(d['token_hash'],d['prompt_length'],d['sequence_length'],'prompt_response')
 assert d['positions']==positions
 n=len(positions)
 assert n==math.ceil(d['prompt_length']/2)+math.ceil((d['sequence_length']-d['prompt_length'])/2)
 assert tuple(d['paired_target'].shape)==(n,20480)
 assert tuple(d['paired_source'].shape)==(n,12800)
 total+=n
 if i in (4096,8192,16384):
  out={'approved':True,'examples':i,'positions':total,'sampling':'50% separately from prompt and response, fixed seed42','checks':['matching cohort IDs and token hashes','exact deterministic half-position selection','source previous-label relative error zero','target/source widths and row counts']}
  (root/'validation'/f'T1_cache_n{i}_approved.json').write_text(json.dumps(out,indent=2)+'\n')
  print(json.dumps(out),flush=True)
