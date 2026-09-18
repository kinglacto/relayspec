from common import *
import shutil,torch
parent=R.parent/'dflash_body_decay_20260911'
for d in ['math','kicad','nanocoder']:
 for suffix in ['train','eval','references','gate_ids']:
  src=parent/'setup'/f'{d}_{suffix}.json';assert src.exists(),src
  shutil.copy2(src,R/'setup'/src.name)
 source=parent/'features'/d
 assert source.exists(),source
 files=sorted(source.glob('*.pt'));assert len(files)==128,(d,len(files))
 dest=R/'features'/d;dest.parent.mkdir(exist_ok=True)
 if not dest.exists():dest.symlink_to(source.resolve())
 check=R/'features'/('check_'+d);check.mkdir(exist_ok=True)
 out=check/files[0].name
 if not out.exists():out.symlink_to(files[0].resolve())
 rows=json.loads((R/'setup'/f'{d}_train.json').read_text());ev=json.loads((R/'setup'/f'{d}_eval.json').read_text())
 assert len(rows)==4096 and len(ev)==128
 assert not {x['group_id'] for x in rows}&{x['group_id'] for x in ev}
 s=torch.load(files[0],weights_only=True,mmap=True);assert s['features'][0].shape[-1]==12800
put(R/'validation/cache.json',{'passed':True,'parent':str(parent),'unique_examples_per_domain':4096,'eval_per_domain':128,'source_hashes':{p.name:sha(p) for p in R.glob('*.py')}})
