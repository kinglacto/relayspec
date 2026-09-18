from pathlib import Path
import json,math
import queue_remaining as q
import controller as c
R=Path(__file__).resolve().parent
assert json.loads((R/'validation/manifest_audit.json').read_text())
records=json.loads((R/'setup/jobs.json').read_text());assert not records,'Do not submit duplicate grid'
tails=['32316','32315'];gates={};fits=[];i=0;estimate=[]
for n in [4096,8192,12288,16384]:
 for a in [8,24,32,64,128]:
  for d in ['math','kicad','nanocoder']:
   if n != 4096 and a != 32: continue
   if (n,a)==(4096,32):continue
   lane=i%2;key=(d,a)
   if key not in gates:gates[key]=q.submit(f'gate_{d}_a{a}',2,20,[tails[lane]],'afterany')
   # Gate has a success sentinel; afterany keeps unrelated cells progressing.
   parents=list(dict.fromkeys([tails[lane],gates[key]]))
   minutes=math.ceil((45+(n/4096)*(5+0.11*a)) if d=='kicad' else (15+(n/4096)*(3+0.025*a)))
   jid=q.submit(f'fit_{d}_n{n}_a{a}',2,minutes,parents,'afterany');tails[lane]=jid;fits.append(jid);i+=1
   estimate.append({'domain':d,'n':n,'anchors':a,'reserved_minutes':minutes})
# One bounded script runs the audit/collector after every fit has terminated.
base=(R/'setup/fit_math_n4096_a8.sh').read_text().split('export SD_DOMAIN=')[0]
(R/'setup/collect.sh').write_text(base+'python collect.py\n')
import subprocess,shlex
subprocess.run(['ssh',c.USER+'@turing.iiit.ac.in','ssh node06 '+shlex.quote('cat > '+c.REMOTE+'/setup/collect.sh')],input=(R/'setup/collect.sh').read_bytes(),check=True)
collector=q.submit('collect',0,20,fits,'afterany')
(R/'setup/grid.json').write_text(json.dumps({'fits':fits,'gates':{str(k):v for k,v in gates.items()},'collector':collector,'reused_cells':3,'cells':24,'reservations':estimate},indent=2))
print('GRID_QUEUED',len(fits),'new fits',len(gates),'gates',collector)
