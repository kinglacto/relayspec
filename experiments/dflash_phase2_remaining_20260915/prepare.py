"""Create runnable Slurm scripts, audit assets, and record manual release decisions.
Does not submit, cancel, or modify jobs. Stage order and GPU estimates are explicit.
"""
from contract import *
import argparse,shlex
p=argparse.ArgumentParser();p.add_argument('--pair',choices=['T1','T2','T3','T4'],required=True);p.add_argument('--node',required=True);p.add_argument('--prompts',default='');p.add_argument('--release',choices=['generation','capture','fit','standalone','serving']);p.add_argument('--audit-note');p.add_argument('--scripts-only',action='store_true');a=p.parse_args()
if a.release:
 assert a.audit_note,'Record the actual manual sample/disagreement review'
 checks=read(run(a.pair)/'validation'/f'{a.release}_checks.json');assert checks['passed'] and checks['fingerprint']==fingerprint(a.pair)
 put(run(a.pair)/'validation'/f'{a.release}_release.json',dict(checks,manual_audit=True,manual_audit_note=a.audit_note));raise SystemExit(0)
c=config(a.pair);missing=[]
for key in ['target_model','source_model','source_draft']+(['native_draft'] if a.pair!='T3' else []):
 if not (resolve(c[key])/'config.json').exists():missing.append(c[key])
for f in list(c['eval'].values())+[c['warmup']]:
 if not resolve(f).exists():missing.append(f)
# Pin files are audited on the execution node, not silently inferred from directory names.
pin_issues=[]
for f,h in c['required_pin_files'].items():
 path=resolve(f)
 if not path.exists():pin_issues.append(dict(file=f,reason='missing'))
 elif not a.scripts_only and sha(path)!=h:pin_issues.append(dict(file=f,reason='hash mismatch'))
put(run(a.pair)/'asset_audit.json',dict(missing=missing,pin_issues=pin_issues,pins_checked=not a.scripts_only,fingerprint=fingerprint(a.pair)))
exe='/home/yashas.kotre/opsd/.venv/bin/python';remote='/tmp/yashas.kotre/spec_decode';rel=str(HERE.relative_to(ROOT));prefix=[exe,f'{rel}/']
stages=[]
def add(name,file,args,gpus=1,minutes=180):stages.append(dict(name=name,command=[exe,f'{rel}/{file}',*args],gpus=gpus,minutes=minutes))
base=['--pair',a.pair]
if a.pair!='T1':
 for stage in ['generate','capture']:
  args=base+['--stage',stage]+(['--prompts',a.prompts] if stage=='generate' else [])
  add(stage+'-small','data.py',args+['--preflight']);add(stage,'data.py',args,minutes=720)
 for small in [True,False]:
  stages.append(dict(name='fit-small' if small else 'fit',command=[exe,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',f'{rel}/fit.py',*base,*(['--preflight'] if small else [])],gpus=2,minutes=180))
add('export','export.py',base)
for small in [True,False]:
 for engine in ['standalone','serving']:
  for method in methods(a.pair):add(f'{engine}-{method}'+('-small' if small else ''),engine+'.py',base+['--method',method]+(['--preflight'] if small else []),minutes=720)
# One arm script keeps engine alive for all dataset/client cells. No hidden extra counts.
for st in stages:
 text='#!/bin/bash\nset -euo pipefail\n'
 text+=f"#SBATCH --job-name=p2-{a.pair}-{st['name']}\n#SBATCH --nodelist={a.node}\n#SBATCH --gres=gpu:{st['gpus']}\n#SBATCH --cpus-per-task={18 if st['gpus']==2 else 10}\n#SBATCH --mem={130 if st['gpus']==2 else 65}G\n#SBATCH --time={st['minutes']}\n"
 text+=f'cd {shlex.quote(remote)}\nexport OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1\n'
 text+=' '.join(shlex.quote(x) for x in st['command'])+'\n'
 f=run(a.pair)/'scripts'/f"{st['name']}.sh";f.parent.mkdir(parents=True,exist_ok=True);f.write_text(text)
put(run(a.pair)/'stages.json',dict(stages=stages,serving=[x for x in matrix() if x['pair']==a.pair],missing_assets=missing,pin_issues=pin_issues,status='prepared_not_submitted',requires_generation_prompts=a.pair!='T1' and not a.prompts))
print(a.pair,len(stages),'scripts prepared;',len(missing),'missing assets;',len(pin_issues),'pin issues; no jobs submitted')
