"""Finalize reports, inventories and verified compact backups after all studies finish."""
from pathlib import Path
import json,subprocess,hashlib,os,shlex
import controller as c
import control
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
F={'nanocoder_objectives':'dflash_nanocoder_objectives_20260909','steering':'dflash_steering_20260909','serving_traffic':'dflash_serving_traffic_20260909','steering_causality':'dflash_steering_causality_20260909'}
reports=['2026-09-09_dflash_'+k+'.md' for k in F]
def read(p):return json.loads(p.read_text())
assert read(R/'results/exact_agreement.json')=={'requests':512,'disagreements':[]}
assert read(ROOT/'experiments'/F['steering']/'results/agreement.json')['passed']
assert read(ROOT/'experiments'/F['serving_traffic']/'results/summary.json')['exact_requests']==4608
assert read(ROOT/'experiments'/F['steering_causality']/'validation/full_readout_audit.json')['passed']
for d in ['math','kicad']:
 x=read(ROOT/'experiments'/F['steering_causality']/'results'/f'{d}.json');assert x['passed'] and len(x['rows'])==32 and all(len(z['conditions'])==21 for z in x['rows'])
subprocess.run(['python3','audit_followup.py'],cwd=R,check=True)
for group,name in F.items():
 r=ROOT/'experiments'/name
 for program in ['report.py']:subprocess.run(['python3',program],cwd=r,check=True)
 resource=read(r/'results/resources.json');report=ROOT/'experiment_logs'/('2026-09-09_dflash_'+group+'.md')
 report.write_text(report.read_text()+f"\n**Measured allocation cost.** {resource['actual_gpu_hours']:.4f} GPU-hours, including startup and validation. All study jobs are terminal; cross-study peak was {resource['cross_family_peak_gpus']} GPUs. Allocation details are in `experiments/{name}/results/resources.json`. Existing feature caches remain available.\n")
 src=ROOT/'experiments/dflash_lora/src'/group;src.mkdir(parents=True,exist_ok=True)
 for p in r.glob('*.py'):
  dest=src/p.name
  if not dest.exists() and not dest.is_symlink():dest.symlink_to(os.path.relpath(p,src))
 (r/'FILES.txt').write_text('\n'.join(sorted(str(p.relative_to(r)) for p in r.rglob('*') if (p.is_file() or p.is_symlink()) and '__pycache__' not in p.parts))+'\n')
# Complete report index without altering historical scientific contents.
index=['# Experiment reports','','Each report records the final valid experiment, methods, metrics and limitations. Validation and operational evidence remain in the backing artifact directories.','', '| Study | Report |','|---|---|']
for p in sorted((ROOT/'experiment_logs').glob('*.md')):
 if p.name=='README.md':continue
 title=p.read_text().splitlines()[0].lstrip('# ').strip();index.append(f'| {title} | [{p.stem}]({p.name}) |')
index += ['', 'Acceptance length τ includes the verifier token. Standalone speed uses summed request timing; explicitly concurrent serving studies use workload makespan. Token equality establishes inference agreement on the tested inputs, not target task accuracy.','']
(ROOT/'experiment_logs/README.md').write_text('\n'.join(index))
# Refresh the live plan; the full result tables remain in the individual reports.
a=read(R/'results/all_resources.json');p=ROOT/'plan.md';text=p.read_text();i=text.index('Status (2026-09-10):');j=text.index('\n\n',i)
text=text[:i]+f"Status (2026-09-10): all four follow-up studies are complete, including the three 12-client serving traffic profiles and 21 causal interventions per Math/KiCad domain. All 6,400 reported timed speculative outputs match their actual active-target AR references exactly. NanoCoder AUF remains below its 1.10× mixture threshold; no NanoCoder mixture was launched. All jobs are terminal, peak {a['peak_gpus']} GPUs, {a['actual_gpu_hours']:.4f} total GPU-hours including validation/startup. Final reports are indexed in `experiment_logs/README.md`; raw outputs, fitting histories, hashes, numerical audits and metrics are preserved in the four study families."+text[j:];p.write_text(text)
p=ROOT/'directory_structure.md';text=p.read_text().replace('Updated 2026-09-09.', 'Updated 2026-09-10.').replace('Node07: `/tmp/yashas.kotre/spec_decode`, subtitle training/features.', 'Node07: `/tmp/yashas.kotre/spec_decode`, current follow-up evaluations, serving, interpretation and verified NanoCoder cache mirror; earlier subtitle artifacts remain.')
i=text.index('## Objective, steering, traffic and causality follow-up');lines=['## Objective, steering, traffic and causality follow-up (complete 2026-09-10)','','Four separate final reports are linked from [the report index](experiment_logs/README.md). All current Python entry points are listed below and linked under `experiments/dflash_lora/src/`.','']
for group,name in F.items():
 r=ROOT/'experiments'/name;lines += [f'`experiments/{name}/`','','```text',*[p.name for p in sorted(r.glob('*.py'))],'setup/       # exact inputs, contracts, immutable recipes and job IDs','validation/  # numerical, token-reference and provenance checks','modules/     # final fitted factors and training histories, where applicable','measurements/ and results/ # raw outputs, all metrics, plots and cost audits','FILES.txt','```','']
p.write_text(text[:i]+'\n'.join(lines))
files=subprocess.check_output(['rg','--files','--hidden','-g','!**/__pycache__/**','-g','!**/.git/**','-g','!**/cache*/**','-g','!**/.venv/**'],cwd=ROOT,text=True).splitlines();(ROOT/'FILES.txt').write_text('\n'.join(sorted(set(files)))+'\n')
(R/'setup/local_controllers.json').write_text(json.dumps({'status':'all scientific jobs and staged controllers complete'},indent=2)+'\n')
# Verify raw final checkpoints before copying compact additions back to node07.
selected=[]
for name in F.values():
 for p in (ROOT/'experiments'/name).rglob('*'):
  if p.is_file() and not p.is_symlink() and not any(x in p.parts for x in ['features','exports','__pycache__']) and p.name not in ['final_backup.json','final_manifest.json','final_transfer_files.txt']:selected.append(p)
selected += [ROOT/p for p in ['plan.md','directory_structure.md','FILES.txt','experiment_logs/README.md','research/2026-09-10_steering_prior_art.md']]+[ROOT/'experiment_logs'/n for n in reports]
selected=sorted(set(selected));manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in selected}
checks={k:v for k,v in manifest.items() if '/modules/' in k and k.endswith('/final.pt')}
jid=control.access()
try:
 # Read hashes using a short script; large SSH-stdin uploads stall on this network.
 code="from pathlib import Path\nimport json,hashlib\nroot=Path('../..')\nnames="+repr(list(F.values()))+"\npaths=[p for name in names for p in (root/'experiments'/name).rglob('*') if p.is_file() and not p.is_symlink() and not any(x in p.parts for x in ['features','exports','__pycache__'])]\npaths+=list((root/'experiment_logs').glob('*.md'))+[root/n for n in ['plan.md','directory_structure.md','FILES.txt','research/2026-09-10_steering_prior_art.md']]\nprint(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.exists()}))"
 actual=json.loads(c.remote(code));assert all(actual.get(k)==v for k,v in checks.items()),'Final checkpoint hash mismatch'
 manifest_path=R/'setup/final_manifest.json';manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
 changed=[p for p in selected if actual.get(str(p.relative_to(ROOT)))!=manifest[str(p.relative_to(ROOT))]]+[manifest_path]
 import sys
 sys.path.insert(0,str(ROOT/'experiments/dflash_steering_causality_20260909'))
 from sync_small import upload
 upload(c,ROOT,changed,control.BASE)
 code="from pathlib import Path\nimport json,hashlib\nroot=Path('../..')\nexpected=json.loads(Path('setup/final_manifest.json').read_text())\nbad=[n for n,h in expected.items() if hashlib.sha256((root/n).read_bytes()).hexdigest()!=h]\nprint(json.dumps(bad))"
 bad=json.loads(c.remote(code));assert not bad,bad
 audit={'passed':True,'verified_files':len(manifest),'logical_bytes':sum(p.stat().st_size for p in selected),'final_checkpoint_count':len(checks),'destination_node':c.NODE,'source_features_retained':'node06 original caches and node07 NanoCoder mirror; no feature deletion','sha256':manifest}
 (R/'results/final_backup.json').write_text(json.dumps(audit,indent=2)+'\n')
 metadata={k:v for k,v in audit.items() if k!='sha256'}
 c.remote("from pathlib import Path\nimport json\naudit="+repr(metadata)+"\naudit['sha256']=json.loads(Path('setup/final_manifest.json').read_text())\nPath('results/final_backup.json').write_text(json.dumps(audit,indent=2)+'\\n')")

finally:c.ssh('scancel '+jid)
print('FOLLOWUP_FINALIZED',len(manifest),a['actual_gpu_hours'],flush=True)
