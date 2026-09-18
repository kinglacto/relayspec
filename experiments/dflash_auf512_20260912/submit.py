import queue_remaining as q
import control as c
import json
R=q.R
p=q.submit('prepare_cases',0,15,[],'afterok');lanes=[[p],[p]];gates=[]
pairs=[(d,k) for d in ['math','kicad','nanocoder'] for k in ['maps_full','fusion_delta','body_r128']]
for i,(d,k) in enumerate(pairs):
 j=q.submit('check_'+d+'_'+k,2,25,lanes[i%2],'afterok');gates.append(j);lanes[i%2]=[j]
lanes=[gates,gates]
for i,(d,k) in enumerate(pairs):
 j=q.submit('full_'+d+'_'+k,2,240 if d=='kicad' else 120,lanes[i%2],'afterok');c.c.ssh('scontrol hold '+j);lanes[i%2]=[j]
print('ALL_NINE_FULL_JOBS_QUEUED_HELD_FOR_MANUAL_GATE_AUDIT')
