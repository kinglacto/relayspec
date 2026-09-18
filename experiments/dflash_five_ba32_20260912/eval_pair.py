"""Two disjoint prompt shards on the two allocated GPUs, no extra allocation."""
import os,sys,subprocess
ids=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(ids)==2,ids
ps=[]
for i,device in enumerate(ids):
 env={**os.environ,'CUDA_VISIBLE_DEVICES':device}
 ps.append(subprocess.Popen([sys.executable,'evaluate.py','--variant','adapted','--worker',str(i),'--workers','2'],env=env))
status=[p.wait() for p in ps];assert status==[0,0],status
