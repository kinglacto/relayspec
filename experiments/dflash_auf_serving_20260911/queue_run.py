import control as c,json
from launch import EXTRA,stage
from queue_remaining import submit
c.shell('prepare_v4','python prepare.py\npython release.py\npython bank.py\npython build_requests.py',EXTRA)
c.shell('references_v4','python references.py\npython build_requests.py',EXTRA)
gates=[];full=[]
for i,policy in enumerate(['oracle','learned']):
 for j,mode in enumerate(['native','mapped']):gates.append(stage(policy,mode,'gate',0,19300+2*i+j))
 for rep in range(2):
  modes=['native','mapped'] if rep==0 else ['mapped','native'];children=[stage(policy,m,'full',rep,19320+i*8+rep*2+j) for j,m in enumerate(modes)]
  full.append(c.shell(policy+'_v4_repeat'+str(rep),'\n'.join('bash setup/'+s+'.sh' for s in children),EXTRA))
c.shell('gate_release_v4','python validate_gates.py',EXTRA);c.shell('collect_v4','python collect.py',EXTRA)
c.sync()
r=submit('references_v4',1,30,[],'afterok');gs=[submit(n,1,25,[r],'afterok') for n in gates];v=submit('gate_release_v4',0,10,gs,'afterok');fs=[submit(n,1,120,[v],'afterok') for n in full];f=submit('collect_v4',0,15,fs,'afterok');print('FINALIZER',f)
