"""Export the predeclared P4 interventions after reviewed numerical checks."""
from pathlib import Path
import torch
import probes_selected as p
from common import read,config,R,sha
here=Path(__file__).resolve().parent
approval=read(here/'validation/selected8k_probes_approved.json')
assert approval['approved'] and approval['probe_code_sha256']==sha(here/'probes_selected.py')
assert approval['scope']=='geometry_and_exports_only'
c=config(R/'configs/T1.json');torch.backends.cuda.matmul.allow_tf32=False
for mode in p.MODES:p.export(c,mode,False)
print('Exported',len(p.MODES),'interventions and controls; full inference remains gated.',flush=True)
