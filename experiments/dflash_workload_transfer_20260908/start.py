from common import *
from launch import SAFE,EXTRA,fetch_many
import control as s
s.sync();j=s.access()
try:print(s.c.remote("exec(open('prepare.py').read())"))
finally:s.c.ssh('scancel '+j)
s.tasks([s.shell('rollout_probe','python generate.py --tag check_subtitle --count 32',SAFE),s.shell('length_probe','python generate.py --tag check_length --count 8 --cap 16',SAFE)],minutes=10)
fetch_many(['rollouts/check_subtitle/00000.json','rollouts/check_length/00000.json'])
s.c.state('subtitle_rollout_probe_pending_manual_review')
