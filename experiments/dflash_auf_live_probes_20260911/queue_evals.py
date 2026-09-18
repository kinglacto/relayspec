from queue_remaining import *
parents=['31455','31456','31457']
ids=[]
for v in ['svd1','svd2','svd4','without_svd2','mean','centered','radial','tangent']:
 jid=submit('eval_'+v,1,150,parents,'afterok')
 c.c.ssh('scontrol hold '+jid);ids.append(jid)
submit('collect',0,15,ids,'afterok')
print('HELD_FOR_MANUAL_GATE_AUDIT',ids)
