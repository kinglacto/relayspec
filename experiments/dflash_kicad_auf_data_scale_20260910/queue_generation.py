"""Start additional distinct KiCad collection after the pool and runtime audits pass."""
from pathlib import Path
import json
import control as c
from launch import EXTRA
from queue_remaining import submit
from sync_support import upload
r=Path('.').resolve()
proof=json.loads((r/'setup/availability.json').read_text());assert proof['old_4096_prefix_exact'] and proof['heldout_overlap']==0
eligible=json.loads((r/'setup/eligible_train.json').read_text());n=min(16000,len(eligible));assert n>4096
rows=[{'group_id':x['group_id'],'messages':x['messages']} for x in eligible[:n]]
assert len({x['group_id'] for x in rows})==n
c.c.write(r/'setup/collection_plan.json',{'total_unique':n,'existing_unique':4096,'new_unique':n-4096,'response_cap':4096,'estimated_generation_minutes_four_gpus':30.37*(n-4096)/4064,'scope':'additional unique KiCad prompts; not repeated epochs'})
(r/'setup/generation_train.json').write_text(json.dumps(rows,ensure_ascii=False)+'\n')
# References remain in pinned source files; avoid keeping a redundant large answer copy.
(r/'setup/eligible_train.json').write_text(json.dumps([{'group_id':x['group_id'],'messages':x['messages']} for x in eligible],ensure_ascii=False)+'\n')
for w in range(4):c.shell('generate_'+str(w),f'python generate_spec.py --tag full --count {n} --cap 4096 --worker {w} --workers 4',EXTRA)
c.shell('finish_collection','python finish_generation.py','export PYTHONPATH='+c.REMOTE)
c.sync();j=c.access()
try:
 gate=json.loads(c.c.remote("from pathlib import Path\nprint(Path('validation/generation_gate.json').read_text())"));assert gate['passed']
 (r/'validation').mkdir(exist_ok=True);c.c.write(r/'validation/generation_gate.json',gate)
 print(c.c.remote("from pathlib import Path\nimport json,os\nr=Path('.').resolve();rows=json.loads((r/'setup/generation_train.json').read_text());old=r.parent/'dflash_kicad_mapping_20260908';dst=r/'rollouts/full';dst.mkdir(parents=True,exist_ok=True);seen=[]\nfor p in sorted((old/'rollouts/full').glob('*.json')):\n x=json.loads(p.read_text());seen.extend(z['group_id'] for z in x['rows']);q=dst/p.name\n if not q.exists():q.symlink_to(os.path.relpath(p,dst))\nassert seen==[x['group_id'] for x in rows[:4096]]\nprint('REUSED_EXACT_PREFIX',len(seen))"))
 upload(c.c,r,[r/'README.md'])
finally:c.c.ssh('scancel '+j)
jobs=[c.c.submit('generate_'+str(w),gpus=1,minutes=150) for w in range(4)]
f=submit('finish_collection',0,15,jobs,'afterok')
c.c.write(r/'setup/queue_handoff.json',{'generation':jobs,'finalize_collection':f,'new_unique_examples':n-4096,'total_unique_examples':n,'cap':4096,'maximum_running_gpus':4,'completion_marker':'results/rollouts_complete.json'})
c.sync();print(c.c.ssh('squeue -h -j '+','.join(jobs+[f])+' -o "%i|%T|%R"'))
