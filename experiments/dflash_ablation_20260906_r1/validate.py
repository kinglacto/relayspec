"""Small validation jobs only. Writes evidence, never automatically approves a sweep."""
import json,time,sys,hashlib
from pathlib import Path
import sweep as s
from specs import screen,LENGTHS
R=s.R

def validation():
 # Wait without consuming GPUs until the already-authorized capture completes.
 source=R.parent/'dflash_features25_20260906'
 while not (source/'manifest.json').exists():
  state=json.loads((source/'state.json').read_text())
  if state['phase'].startswith('stopped'):raise RuntimeError(state)
  s.c.state('waiting_for_25pct_cache_before_validation');time.sleep(30)
 assert json.loads((source/'manifest.json').read_text())['complete']
 output=s.REMOTE+'/validation/probe'
 extra='export SD_SWEEP_OUTPUT='+output
 # Covers all four length crops and both train/dev source splits.
 s.c.state('small_head_capture_validation')
 tasks=[]
 for l in LENGTHS:
  tasks.append(s.shell(f'probe_head_{l}',f'SD_HEAD_CAPTURE=1 python capture_head.py {l} train --count 8\nSD_HEAD_CAPTURE=1 python capture_head.py {l} dev --count 8',extra))
 s.tasks(tasks)
 variants=screen(512);modules={m.id:m for v in variants for m in v.modules()}
 s.c.state('small_mapper_fit_validation')
 s.tasks([s.shell('probe_fit_'+m.id,'python train.py '+s.module_recipe(m)+' --probe',extra) for m in modules.values()])
 s.c.state('runtime_and_greedy_verifier_validation')
 tasks=[]
 for v in variants:
  p=s.recipe(v)
  tasks.append(s.shell('probe_runtime_'+v.id,'python export.py '+p+'\nSD_VERIFIER_AUDIT='+output+'/verifier_'+v.id+'.jsonl python benchmark.py '+p+' --split dev --count 8 --cap 64 --tag runtime',extra))
 s.tasks(tasks)
 jid=s.access()
 try:
  evidence=json.loads(s.c.remote("""import json
from pathlib import Path
p=Path('validation/probe');bench=list((p/'measurements/runtime').glob('*.summary.json'));assert len(bench)==18
refs=list((p/'measurements/runtime').glob('*-references.json'));assert len(refs)==18
assert all(all(x['passed'] for x in json.loads(f.read_text())) for f in refs)
audits=list(p.glob('verifier_*.jsonl'));assert len(audits)==18
counts=[]
for f in audits:
 rows=[json.loads(x) for x in f.read_text().splitlines()];assert rows and all(x['passed'] for x in rows);counts.append({'file':f.name,'checked_tokens':sum(x['checked_tokens'] for x in rows),'accepted':sum(x['accepted'] for x in rows),'rejections':sum(x['rejections'] for x in rows)})
print(json.dumps({'automated_passed':True,'runtime_variants':18,'audits':counts,'benchmarks':[json.loads(x.read_text()) for x in bench],'manual_audit_required':True}))
"""))
 finally:s.c.ssh('scancel '+jid)
 (R/'validation').mkdir(exist_ok=True);s.put(R/'validation/evidence.json',evidence)
 s.c.state('automated_validation_passed; manual audit and measured cost review pending; sweep unlaunched')
if __name__=='__main__':
 try:validation()
 except Exception as e:s.c.state('validation_stopped: '+repr(e));raise
