"""Transfer verified checkpoint, run two bounded probes, retain exact outputs."""
import json,subprocess,shlex,time
from pathlib import Path
import control as c
import launch
R=Path(__file__).resolve().parent
while not (R/'setup/download_verified.json').exists():time.sleep(30)
c.c.state('transferring_verified_target')
jid=c.access()
try:
    tar=subprocess.Popen(['tar','-cf','-','-C',str(R),'target','validation'],stdout=subprocess.PIPE)
    subprocess.run(['ssh',c.c.USER+'@turing.iiit.ac.in','ssh node06 '+shlex.quote('mkdir -p '+c.REMOTE+' && tar -xf - -C '+c.REMOTE)],stdin=tar.stdout,check=True)
    tar.stdout.close();assert tar.wait()==0
finally:c.c.ssh('scancel '+jid)
for mode in ['ar','native']:
    c.shell('probe_'+mode,'python probe.py --mode '+mode,launch.EXTRA)
c.sync()
ids=[c.c.submit('probe_'+m,gpus=1,minutes=15) for m in ['ar','native']]
c.c.state('bounded_loader_and_decoding_probes')
c.c.wait(ids)
results={m:c.fetch('validation/'+m+'_probe.json') for m in ['ar','native']}
diff=[]
for a,b in zip(results['ar']['rows'],results['native']['rows']):
    if (a['output_ids'],a['finish_reason'],a['stop_reason'])!=(b['output_ids'],b['finish_reason'],b['stop_reason']):diff.append(a['case'])
c.put(R/'validation/probe_comparison.json',{'disagreements':diff,'count':len(results['ar']['rows']),'manual_audit_pending':True})
c.c.state('probe_outputs_ready_for_manual_audit')
