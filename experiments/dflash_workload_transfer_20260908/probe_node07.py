from common import *
from launch_node07 import SAFE,EXTRA,fetch_many
import control_node07 as s
assert json.loads((R/'validation/rollout_release.json').read_text())['passed']
s.tasks([s.shell('capture_probe','python capture.py --tag check_subtitle',SAFE)]+[s.shell('position_'+w+'_'+t,f'python evaluate.py --workload {w} --target {t} --variant original --tag poscheck --count 8',SAFE) for w,t in [('math','math'),('subtitle','subtitle'),('subtitle','base')]],minutes=10)
fetch_many(['features/check_subtitle/00000.json']+[f'measurements/poscheck_{w}_{t}_original/native.json' for w,t in [('math','math'),('subtitle','subtitle'),('subtitle','base')]])
s.tasks([s.shell('train_check_'+k,f'python check.py --kind {k}\npython boundary.py --kind {k}',EXTRA) for k in ['fusion_r56','draft_r3']],minutes=10)
fetch_many([f'validation/{p}_{k}.json' for p in ['check_r3','boundary'] for k in ['fusion_r56','draft_r3']])
s.tasks([s.shell('export_check_'+k,f'python evaluate.py --workload subtitle --target subtitle --variant subtitle_{v} --tag check_r3 --count 8',SAFE) for k,v in [('fusion_r56','fusion'),('draft_r3','body')]],minutes=10)
fetch_many([f'measurements/check_r3_subtitle_subtitle_subtitle_{v}/mapped.json' for v in ['fusion','body']])
s.c.state('implementation_probe_complete_pending_manual_audit')
