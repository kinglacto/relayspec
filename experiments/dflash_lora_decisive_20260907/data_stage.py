from common import *
from launch import SAFE,EXTRA,fetch_many
import control as s
assert all(not x['differences'] for x in json.loads((R/'validation/probe_tokens.json').read_text()).values())
s.tasks([s.shell('capture_base_probe','python capture.py --tag check_base',SAFE),s.shell('base_length_probe','python generate.py --tag check_base_length --count 8 --cap 16',SAFE)],minutes=10)
fetch_many(['features/check_base/00000.json','rollouts/check_base_length/00000.json'])
s.tasks([s.shell('direct_rank2_adapted','torchrun --standalone --nproc_per_node=2 train.py --kind fusion_r2 --tag adapted --output-tag adapted --epochs 3',EXTRA)],gpus=2,minutes=15)
fetch_many(['modules/adapted/fusion_r2/summary.json'])
s.c.state('adapted_rank2_fit_done_base_capture_pending_audit')
