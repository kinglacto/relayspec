import queue_remaining as q
import control as c
p=q.submit('pca',1,20,['31717','31718'],'afterok');lanes=[[p],[p]];gates=[]
pairs=[(d,k) for d in ['math','kicad','nanocoder'] for k in ['maps_r28','maps_r56','maps_r128']]
for i,(d,k) in enumerate(pairs):
 j=q.submit('check_'+d+'_'+k,2,10,lanes[i%2],'afterok');gates.append(j);lanes[i%2]=[j]
lanes=[gates,gates]
for i,(d,k) in enumerate(pairs):
 j=q.submit('full_'+d+'_'+k,2,150 if d=='kicad' else 55,lanes[i%2],'afterok');c.c.ssh('scontrol hold '+j);lanes[i%2]=[j]
q.submit('collect',0,10,[j for lane in lanes for j in lane],'afterok')
print('ALL_NINE_QUEUED_FULL_JOBS_HELD_FOR_GATE_AUDIT',flush=True)
