from common import *
import subprocess,argparse
p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True);p.add_argument('--gate',action='store_true');a=p.parse_args()
variants=['native','prior','control_fusion_r56','mixture_fusion_r56','control_draft_r32','mixture_draft_r32']
variants=variants[a.worker%len(variants):]+variants[:a.worker%len(variants)]
for suite in ['control','mixture']:
 for v in variants:
  cmd=[sys.executable,'evaluate.py','--suite',suite,'--variant',v,'--worker',str(a.worker),'--workers','4' if not a.gate else '1']
  if a.gate:cmd+=['--gate']
  subprocess.run(cmd,check=True)
