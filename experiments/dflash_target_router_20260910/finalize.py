from pathlib import Path
import json,subprocess,hashlib,os
import control as c
from sync_support import upload
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
s=json.loads((R/'results/summary.json').read_text());assert s['complete'] and s['exact_requests']==2304 and s['routing_accuracy']==1
subprocess.run(['python3','resource_audit.py'],cwd=R,check=True);subprocess.run(['python3','report.py'],cwd=R,check=True)
report=ROOT/'experiment_logs/2026-09-10_dflash_target_router.md';resource=json.loads((R/'results/resources.json').read_text())
index=ROOT/'experiment_logs/README.md';lines=index.read_text().splitlines();position=next((i for i,x in enumerate(lines) if x.startswith('| Learned target-LoRA')),None);row='| Learned target-LoRA selection with matched DFlash adaptation | [2026-09-10_dflash_target_router](2026-09-10_dflash_target_router.md) |'
if position is None:
 i=max(i for i,x in enumerate(lines) if x.startswith('|'));lines.insert(i+1,row)
else:lines[position]=row
index.write_text('\n'.join(lines)+'\n')
p=ROOT/'plan.md';text=p.read_text();needle='## Target-LoRA router experiment — authorized 2026-09-10';text=text.replace(needle,'## Target-LoRA router experiment — complete 2026-09-10',1);i=text.index('\n\n',text.index('## Target-LoRA router experiment'))
summary=f"\n\nCompleted: router training {json.loads((R/'results/router.json').read_text())['training_seconds_cpu']:.3f} CPU seconds, 384/384 correct source-domain decisions. All 2,304 reported timed outputs match selected-target AR. Adapted/native routed speedups: "+', '.join(f"{r['mapped_speedup_vs_routed_native']:.4f}×" for r in s['comparisons'])+f". {resource['actual_gpu_hours']:.4f} actual GPU-hours, peak {resource['peak_gpus']}; all jobs terminal. This is request-level hard routing, not token-level target mixing or a quality-oracle router. Final report: `experiment_logs/2026-09-10_dflash_target_router.md`."
text=text[:i]+summary+text[i:];p.write_text(text)
src=ROOT/'experiments/dflash_lora/src/target_router';src.mkdir(parents=True,exist_ok=True)
for p in R.glob('*.py'):
 dest=src/p.name
 if not dest.exists() and not dest.is_symlink():dest.symlink_to(os.path.relpath(p,src))
(R/'FILES.txt').write_text('\n'.join(sorted(str(p.relative_to(R)) for p in R.rglob('*') if (p.is_file() or p.is_symlink()) and '__pycache__' not in p.parts))+'\n')
p=ROOT/'directory_structure.md';text=p.read_text();heading='## Learned target-LoRA router (2026-09-10)'
tail=''
if heading in text:
 start=text.index(heading);end=text.find('\n## ',start+len(heading));tail=text[end:] if end>=0 else '';text=text[:start]
text+='\n'+heading+'\n\n`experiments/dflash_target_router_20260910/` — request-level target selection with the same DFlash adapter ID; complete methods/results in [the report](experiment_logs/2026-09-10_dflash_target_router.md).\n\n```text\n'+'\n'.join(p.name for p in sorted(R.glob('*.py')))+'\ndata/          # user-only training records and source identifiers\nmodules/       # canonical sklearn fit and sparse inference export\nsetup/         # protocols, schedules, runtime pins and immutable jobs\nvalidation/    # input contracts, canonical parity and exact-output gates\nmeasurements/  # raw streaming results and routing metadata\nresults/       # all metrics, acceptance survival and costs\nFILES.txt\n```\n';p.write_text(text+tail)
files=subprocess.check_output(['rg','--files','--hidden','-g','!**/__pycache__/**','-g','!**/.git/**','-g','!**/cache*/**','-g','!**/.venv/**'],cwd=ROOT,text=True).splitlines();files += [str((R/'results/backup.json').relative_to(ROOT)),str((R/'setup/backup_manifest.json').relative_to(ROOT))];(ROOT/'FILES.txt').write_text('\n'.join(sorted(set(files)))+'\n')
selected=[p for p in R.rglob('*') if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts and p.name not in ['backup.json','backup_manifest.json']]+[report,index,ROOT/'plan.md',ROOT/'directory_structure.md',ROOT/'FILES.txt',ROOT/'turing_guide.md']
manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in selected};mp=R/'setup/backup_manifest.json';mp.write_text(json.dumps(manifest,indent=2)+'\n')
jid=c.access()
try:
 code="from pathlib import Path\nimport json,hashlib\nroot=Path('../..')\npaths=[p for p in Path('.').rglob('*') if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts]\nprint(json.dumps({str(p.resolve().relative_to(root.resolve())):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}))"
 existing=json.loads(c.c.remote(code));changed=[p for p in selected if existing.get(str(p.relative_to(ROOT)))!=manifest[str(p.relative_to(ROOT))]]+[mp];upload(c.c,ROOT,changed,c.BASE)
 code="from pathlib import Path\nimport json,hashlib\nroot=Path('../..')\nx=json.loads(Path('setup/backup_manifest.json').read_text())\nprint(json.dumps([n for n,h in x.items() if hashlib.sha256((root/n).read_bytes()).hexdigest()!=h]))"
 assert json.loads(c.c.remote(code))==[]
 meta={'passed':True,'verified_files':len(manifest),'logical_bytes':sum(p.stat().st_size for p in selected),'node':c.c.NODE};audit={**meta,'sha256':manifest};(R/'results/backup.json').write_text(json.dumps(audit,indent=2)+'\n')
 c.c.remote("from pathlib import Path\nimport json\nx="+repr(meta)+"\nx['sha256']=json.loads(Path('setup/backup_manifest.json').read_text())\nPath('results/backup.json').write_text(json.dumps(x,indent=2)+'\\n')")
finally:c.c.ssh('scancel '+jid)
print('TARGET_ROUTER_FINALIZED',resource['actual_gpu_hours'],len(manifest),flush=True)
