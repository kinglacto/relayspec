"""Resume planned wall-limit interruptions, then enforce complete training coverage."""
from common import *
import subprocess,sys
parents=['30645','30646']
raw=subprocess.check_output(['sacct','-n','-P','-j',','.join(parents),'--format=JobID,State,ElapsedRaw'],text=True)
states={a[0]:(a[1],int(a[2])) for line in raw.splitlines() if (a:=line.split('|'))[0] in parents}
assert len(states)==2
for jid,(state,elapsed) in states.items():
 assert state=='COMPLETED' or (state in ['FAILED','TIMEOUT'] and elapsed>=10700),(jid,state,elapsed)
for arch in ['linear56','full','mlp56']:
 for obj in ['ce','mse','ce_mse']:
  summary=R/'modules'/f'{arch}_{obj}'/'summary.json'
  if not summary.exists():
   subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2','train.py','--arch',arch,'--objective',obj],check=True)
  x=json.loads(summary.read_text());assert x['steps']==6759 and x['count']==18019 and x['labels_seen']==15782823
put(R/'validation/all_fits_complete.json',{'passed':True,'variants':9,'examples_each':18019,'steps_each':6759,'supervised_labels_each':15782823})
print('ALL_NINE_FITS_COMPLETE',flush=True)
