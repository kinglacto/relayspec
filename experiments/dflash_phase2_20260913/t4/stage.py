from pathlib import Path
import json,hashlib,shutil,tarfile
src=Path('/scratch/node07/aryama.murthy/handoff-transfer-20260911/cross-full4096');out=Path('/scratch/node09/yashas.kotre/spec_decode/experiments/dflash_phase2_20260913/t4');out.mkdir(parents=True,exist_ok=True)
with tarfile.open('/home/yashas.kotre/spec_decode/phase2_shared_audit/t4_source.tar.gz') as t:t.extractall(out/'upstream')
idx=json.loads((src/'index.json').read_text());rows=[];align=[]
for chunk in sorted((src/'chunks').iterdir()):
 if not (chunk/'train.json').exists():continue
 part=json.loads((chunk/'train.json').read_text());rows+=part;dest=out/'data/chunks'/chunk.name;dest.mkdir(parents=True,exist_ok=True)
 for n in ['train.json','source-label-alignment.json']:shutil.copyfile(chunk/n,dest/n)
 align += [{'chunk':chunk.name,'row_index':i} for i in range(len(part))]
assert len(rows)==len(align)==4096 and len({x['group_id'] for x in rows})==4096
(out/'data').mkdir(exist_ok=True);(out/'data/rollouts.json').write_text(json.dumps(rows));(out/'data/alignment.json').write_text(json.dumps(align));(out/'data/original_index.json').write_text(json.dumps(idx))
for name in ['transfer.json','summary.json','resume.pt','epoch-1/export/config.json','epoch-1/export/model.safetensors']:
 p=src/'initializers-e1'/name;q=out/'initializer'/name;q.parent.mkdir(parents=True,exist_ok=True)
 if p.exists() and (not q.exists() or q.stat().st_size!=p.stat().st_size):shutil.copyfile(p,q)
print('staged',len(rows),'rollouts and initializer',flush=True)
