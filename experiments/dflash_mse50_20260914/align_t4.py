"""Canonical shared-prefix eligibility; no invented cross-tokenizer feature labels."""
import sys,json,hashlib,random,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913/t4'))
from paths import Alignment,SOURCE,TARGET,R as OLD
from transformers import AutoTokenizer
from experiments.handoff_transfer.cross.alignment import aligned_blocks
p=argparse.ArgumentParser();p.add_argument('--full',action='store_true');a=p.parse_args()
root=HERE/'t4';out=root/('alignment' if a.full else 'alignment_gate');out.mkdir(parents=True,exist_ok=True)
if a.full:assert (HERE/'validation/T4_alignment_approved.json').exists()
rows=json.loads((OLD/'data/rollouts.json').read_text());cache=Alignment()
s=AutoTokenizer.from_pretrained(SOURCE,local_files_only=True);t=AutoTokenizer.from_pretrained(TARGET,local_files_only=True)
order=sorted(range(len(rows)),key=lambda i:len(rows[i]['full_ids']))
indices=list(range(len(rows))) if a.full else [order[j] for j in [0,1,1024,2048,3072,4093,4094,4095]]
summary=[]
for i in indices:
 dest=out/f'{i}.json'
 if dest.exists():summary.append(json.loads(dest.read_text())['counts']);continue
 row=rows[i];v=cache[i];ids=row['full_ids'];n=len(row['prompt_token_ids']);assert row['group_id']==v['group_id']
 prompt=aligned_blocks(ids,1,s,t,candidate_positions=range(1,n));assert prompt['source_ids']==v['source_ids']
 # Audit cached response alignment at representative boundaries, as original capture did.
 ks=[b['target_anchor'] for b in v['blocks']];test=aligned_blocks(ids,n,s,t,candidate_positions=ks[::max(1,len(ks)//32)])
 by={b['target_anchor']:b for b in v['blocks']};assert test['source_ids']==v['source_ids']
 assert all(b==by[b['target_anchor']] for b in test['blocks'])
 selected=[];counts={'index':i,'prompt_tokens':n,'response_tokens':len(ids)-n}
 for name,blocks in [('prompt',prompt['blocks']),('response',v['blocks'])]:
  seed=int(hashlib.sha256(f'42:{row["group_id"]}:mse50:{name}'.encode()).hexdigest()[:16],16)
  quota=((n if name=='prompt' else len(ids)-n)+1)//2
  if len(blocks)<quota:raise ValueError(f'{i} {name}: only {len(blocks)} aligned boundaries for quota {quota}; no fabricated labels')
  take=random.Random(seed).sample(blocks,quota)
  selected += [{'target_anchor':b['target_anchor'],'source_anchor':b['source_anchor']} for b in take]
  counts[name+'_eligible']=len(blocks);counts[name+'_selected']=len(take)
 assert selected
 payload={'group_id':row['group_id'],'token_hash':hashlib.sha256(json.dumps(ids).encode()).hexdigest(),'source_hash':hashlib.sha256(json.dumps(v['source_ids']).encode()).hexdigest(),'pairs':sorted(selected,key=lambda b:b['target_anchor']),'counts':counts}
 tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(payload));tmp.replace(dest);summary.append(counts)
 if len(summary)%32==0:print('ALIGN',len(summary),flush=True)
(out/'summary.json').write_text(json.dumps({'complete':True,'indices':indices,'counts':summary,'scope':'half of raw target-token count per segment, drawn only from valid shared-prefix boundaries'},indent=2))
