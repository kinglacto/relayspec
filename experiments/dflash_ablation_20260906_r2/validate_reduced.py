"""Bounded validation of revised final-checkpoint training; no full-run auto-approval."""
import json,hashlib
from pathlib import Path
import sweep_r2 as s
from specs import reduced,Variant
R=s.R
s.prepare();s.sync()
j=s.access()
try:
 s.c.remote("from pathlib import Path\np=Path('validation/probe/head_features/4096');p.mkdir(parents=True,exist_ok=True)\nt=p/'train'\nif not t.exists(): t.symlink_to(Path('../dflash_ablation_20260906_r1/validation/probe/head_features/4096/train').resolve(),target_is_directory=True)")
finally:s.c.ssh('scancel '+j)
extra='export SD_SWEEP_OUTPUT='+s.REMOTE+'/validation/probe'
vs=[v for v in reduced() if v.size==4096]
mods={m.id:m for v in vs for m in v.modules()}
s.tasks([s.shell('check_fit_'+m.id,'python train.py '+s.module_recipe(m)+' --probe',extra) for m in mods.values()])
# Runtime code is unchanged from the previous18 audited variants; exercise revised
# final-checkpoint export with both fusion backbones and E/H composition.
vs=[Variant(4096,context=('added','linear'),embedding='linear',head='linear'),Variant(4096,context=('replacement','post'))]
s.tasks([s.shell('check_runtime_'+v.id,'python export.py '+s.recipe(v)+'\nSD_VERIFIER_AUDIT='+s.REMOTE+'/validation/probe/verifier_'+v.id+'.jsonl python benchmark_r2.py '+s.recipe(v)+' --split eval --count 8 --cap 64 --tag check',extra) for v in vs])
j=s.access()
try:
 evidence=json.loads(s.c.remote("""import json
from pathlib import Path
p=Path('validation/probe')
fits=[json.loads(x.read_text()) for x in (p/'modules').glob('*/summary.json')]
assert len(fits)==8 and all(x['actual_dev_examples']==0 and x['selected_epoch']==2 and len(x['history'])==3 for x in fits)
refs=[json.loads(x.read_text()) for x in (p/'measurements/check').glob('*-references.json')]
assert len(refs)==2 and all(z['passed'] for x in refs for z in x)
audit=[json.loads(z) for f in p.glob('verifier_*.jsonl') for z in f.read_text().splitlines()]
assert audit and all(z['passed'] for z in audit)
print(json.dumps({'fits':fits,'references':refs,'verifier_checks':len(audit),'checked_tokens':sum(x['checked_tokens'] for x in audit),'passed':True}))
"""))
finally:s.c.ssh('scancel '+j)
s.put(R/'validation/reduced_evidence.json',evidence)
s.c.state('reduced_validation_passed_pending_manual_audit')
