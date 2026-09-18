from pathlib import Path
import json,hashlib,random,sys,shutil
R=Path(__file__).resolve().parent;source=R.parent/'dflash_ready_20260913/setup/qwen8b_data';dest=R/'router'
for sub in ['setup','data','validation','results']:(dest/sub).mkdir(parents=True,exist_ok=True)
out={};systems={};domains=['math','codealpaca']
for split,n in [('train',4096),('eval',128)]:
 out[split]=[]
 for label,d in enumerate(domains):
  rows=json.loads((source/f'{d}_{split}.json').read_text());assert len(rows)==n
  for row in rows:
   user='\n\n'.join(m['content'] for m in row['messages'] if m['role']=='user')
   if d=='math':
    prefix="Solve the math problem. Show brief reasoning, then end with '#### <answer>'.\n\nProblem: "
    assert user.startswith(prefix) and user.endswith('\nSolution:');text=user[len(prefix):-len('\nSolution:')]
   else:text=user
   ss=[m['content'] for m in row['messages'] if m['role']=='system'];systems.setdefault(d,ss);assert systems[d]==ss
   out[split].append(dict(group_id=row['group_id'],text=text,label=label,domain=d,text_sha256=hashlib.sha256(text.encode()).hexdigest()))
 hashes=[{r['text_sha256'] for r in out[k]} for k in out]
 if len(hashes)==2:assert not hashes[0]&hashes[1]
 (dest/('data' if split=='train' else 'setup')/f'{split}.json').write_text(json.dumps(out[split],indent=2))
(dest/'setup/systems.json').write_text(json.dumps(systems,indent=2));(dest/'setup/protocol.json').write_text(json.dumps(dict(domains=domains,training_examples=8192,eval_examples=256,router_input='User text only; math instruction wrapper removed; no system message, source ID, output or token cap.',labels='Source-domain identity; not optimal-expert labels.',target_choice='Request-level top1, fixed through sequence.',seed=42),indent=2))
