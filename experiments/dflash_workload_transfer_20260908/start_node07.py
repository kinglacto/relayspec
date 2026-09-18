from common import *
from launch_node07 import SAFE,EXTRA,fetch_many
import control_node07 as s
assert json.loads((R/'validation/migration_node07.json').read_text())['passed']
s.sync();j=s.access()
try:print(s.c.remote("exec(open('prepare.py').read())"))
finally:s.c.ssh('scancel '+j)
s.tasks([s.shell('rollout_probe_node07',"python -c 'import torch; name=torch.cuda.get_device_name(); print(name); assert name == \"NVIDIA L40S\"'\npython generate.py --tag check_subtitle --count 32",SAFE),s.shell('length_probe_node07',"python -c 'import torch; name=torch.cuda.get_device_name(); print(name); assert name == \"NVIDIA L40S\"'\npython generate.py --tag check_length --count 8 --cap 16",SAFE)],minutes=10)
fetch_many(['rollouts/check_subtitle/00000.json','rollouts/check_length/00000.json'])
s.c.state('subtitle_rollout_probe_pending_manual_review')
