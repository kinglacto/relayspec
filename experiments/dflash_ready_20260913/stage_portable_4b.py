from pathlib import Path
import sys,json,subprocess,shlex
R=Path(__file__).resolve().parent;root=R.parents[1];portable=R.parent/'dflash_portable_deployment_20260913'
sys.path.insert(0,str(R.parent/'dflash_auf_scaling_20260912'));import controller as c
node='node08';base='/scratch/'+node+'/yashas.kotre/spec_decode/';dest=base+str(portable.relative_to(root))
c.ssh('mkdir -p '+dest+'/setup/runtime '+dest+'/setup/router '+dest+'/measurements '+dest+'/validation')
for p in list(portable.glob('*.py'))+[portable/'run.sh',portable/'setup/runtime/sitecustomize.py']:
 subprocess.run(['scp',str(p),c.USER+'@turing.iiit.ac.in:'+base+str(p.relative_to(root))],check=True)
script=f'''from pathlib import Path
import shutil,hashlib,json
src=Path({base!r})/'experiments/dflash_peak_deployment_20260912';dest=Path({dest!r});audit=[]
for old,new in [('setup/triple_bank.pt','setup/qwen4b_bank.pt'),('setup/systems.json','setup/systems.json'),('setup/requests_oracle_trial0.json','setup/requests_oracle_trial0.json'),('setup/requests_learned_trial0.json','setup/requests_learned_trial0.json'),('setup/router/router.npz','setup/router/router.npz'),('setup/router/vocabulary.json','setup/router/vocabulary.json')]:
 a=src/old;b=dest/new
 if not b.exists():shutil.copy2(a,b)
 h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 assert h(a)==h(b);audit.append(dict(file=new,sha256=h(b)))
(dest/'setup/staging.json').write_text(json.dumps(audit,indent=2))
'''
c.ssh('python3 -c '+shlex.quote(script))
p=R/'setup/launch_plan.json';plan=json.loads(p.read_text())
for t in plan['tasks']:
 if t['platform']=='l40s' and t['size']=='qwen4b' and t['kind']=='deployment' and t['method']=='eagle3':
  t['unresolved']=[];t['runtime_status']='Prepared live-target LoRA gate; full requires audited release.'
p.write_text(json.dumps(plan,indent=2));subprocess.run(['scp',str(p),c.USER+'@turing.iiit.ac.in:'+base+str(p.relative_to(root))],check=True)
subprocess.run(['python3',str(R/'launch_gate.py'),'l40s_qwen4b_oracle_c1_eagle3','--node',node,'--minutes','30'],check=True)
