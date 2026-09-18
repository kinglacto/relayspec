"""Inventory research provenance without launching work or altering experiments.

The remote scan stays inside this user's spec_decode roots, does not follow
symlinks, and never opens tensors or credentials. Presence is not completeness.
"""
import argparse
import collections
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'maintenance/repository_cleanup_20260918'
CODE = {'.py', '.sh', '.sbatch', '.slurm', '.patch'}
SKIP = {'upstream', '__pycache__', '.pytest_cache', '.git', '.cache', 'cache',
        'hf_cache', 'site-packages', 'node_modules', 'envs', 'venv', '.venv',
        'runtime_515', 'ipc'}
REMOTE_SCAN = r'''
import os,json,stat,hashlib
from pathlib import Path
from collections import Counter
skip=set(__SKIP__)
code=set(__CODE__)
out={}
for n in range(1,15):
 node='node%02d'%n
 root=Path('/scratch')/node/'yashas.kotre/spec_decode'
 if not root.is_dir():continue
 studies={};errors=[]
 try:dirs=list((root/'experiments').iterdir())
 except OSError as e:out[node]={'root':str(root),'error':str(e)};continue
 for study in sorted(dirs):
  if study.is_symlink() or not study.is_dir():continue
  counts=Counter();total=0;sources=[];evidence=[];tensors=[]
  for folder,ds,fs in os.walk(study,followlinks=False,onerror=lambda e:errors.append(str(study)+': '+str(e))):
   ds[:]=[d for d in ds if d not in skip and not d.startswith('.venv') and not (Path(folder)/d).is_symlink()]
   for name in fs:
    p=Path(folder)/name
    if p.is_symlink():continue
    try:s=p.stat()
    except OSError as e:errors.append(str(p)+': '+str(e));continue
    if not stat.S_ISREG(s.st_mode):continue
    counts[p.suffix]+=1;total+=s.st_size
    rel=str(p.relative_to(root))
    if p.suffix in code and s.st_size<2_000_000:
     try:sources.append({'path':rel,'bytes':s.st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
     except OSError as e:errors.append(str(p)+': '+str(e))
    elif p.suffix in {'.pt','.safetensors','.bin','.pth'} and not any(x in p.parts for x in ['features','capture','cache','data','rollouts','target','draft']):
     tensors.append({'path':rel,'bytes':s.st_size})
    elif p.suffix in {'.json','.csv','.jsonl'} and (any(x in p.parts for x in ['results','measurements','provenance','artifacts','analysis','eval','standalone','serving']) or any(x in p.stem for x in ['summary','metrics','table'])):
     evidence.append({'path':rel,'bytes':s.st_size})
  studies[study.name]={'files_by_suffix':dict(counts),'bytes_excluding_skipped':total,'code':sources,'evidence':evidence,'checkpoint_candidates':tensors}
 out[node]={'root':str(root),'studies':studies,'errors':errors}
print(json.dumps(out))
'''


def files(base):
    for folder, ds, fs in os.walk(base, followlinks=False):
        ds[:] = sorted(d for d in ds if d not in SKIP and not d.startswith('.venv')
                       and not (Path(folder)/d).is_symlink())
        for name in sorted(fs):
            p = Path(folder)/name
            if p.is_file() and not p.is_symlink():
                yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--remote', action='store_true')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.remote:
        script = REMOTE_SCAN.replace('__SKIP__', repr(sorted(SKIP))).replace('__CODE__', repr(sorted(CODE)))
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                                 'yashas.kotre@turing.iiit.ac.in', 'python3 -'],
                                input=script, text=True, capture_output=True, check=True)
        remote = json.loads(result.stdout)
        (OUT/'remote_inventory.json').write_text(json.dumps(remote, indent=2)+'\n')
    else:
        remote = json.loads((OUT/'remote_inventory.json').read_text()) if (OUT/'remote_inventory.json').exists() else {}
    studies = {p.name: p for p in (ROOT/'experiments').iterdir()
               if p.is_dir() and not p.is_symlink() and not p.name.startswith(('_', '.'))}
    doc_refs = collections.defaultdict(list)
    documents = list((ROOT/'experiment_logs').glob('*.md'))
    documents += [ROOT/n for n in ['phase1_results.md','phase1_probe.md','phase2.md','phase2_results.md','phase2_probe.md',
                                   'new_phase1.md','new_phase2.md','eagle_auf_results.md','small_scaling.md']]
    documents += list((ROOT/'paper').rglob('*.tex'))
    for doc in documents:
        text = doc.read_text(errors='replace')
        for name in studies:
            if name in text:
                doc_refs[name].append(str(doc.relative_to(ROOT)))
    records = {}
    for name, study in sorted(studies.items()):
        paths = list(files(study))
        src = [p for p in paths if p.suffix in CODE]
        evidence = [p for p in paths if p.suffix in {'.json','.csv','.jsonl'}
                    and (any(x in p.relative_to(study).parts for x in ['results','measurements','provenance','artifacts','analysis','eval','standalone','serving'])
                         or any(x in p.stem for x in ['summary','metrics','table']))]
        dependencies = set()
        for p in src:
            if p.stat().st_size > 2_000_000:
                continue
            dependencies.update(re.findall(r'(?:experiments/|experiments["\x27]\s*/\s*["\x27])(dflash_[A-Za-z0-9_]+|phase1_[A-Za-z0-9_]+)', p.read_text(errors='replace')))
        dependencies.discard(name)
        nodes = {node: data['studies'][name] for node,data in remote.items() if name in data.get('studies',{})}
        records[name] = {'code': [str(p.relative_to(ROOT)) for p in src],
                         'local_evidence': [str(p.relative_to(ROOT)) for p in evidence],
                         'referenced_by': doc_refs[name], 'code_dependencies': sorted(dependencies),
                         'remote_nodes': {node:{'code':len(d['code']),'evidence':len(d['evidence']),
                                               'checkpoint_candidates':len(d['checkpoint_candidates'])} for node,d in nodes.items()}}
    payload = {'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'scope':'Presence audit, not a claim of complete tensor shards or scientific validity. No tensors read. Vendor/cache trees excluded.',
               'studies':records}
    (OUT/'coverage.json').write_text(json.dumps(payload,indent=2)+'\n')
    lines = ['# Experiment code and artifact coverage', '', payload['scope'], '',
             'All retained experiment families are listed, including historical dependencies and preparation-only families. '
             'Remote file-level paths are in `remote_inventory.json`; local source and evidence paths are in `coverage.json`. '
             'A code/evidence count is a presence check, not a completed experiment count. Checkpoints are candidates identified by file type and path.', '',
             '| Family | Local source files | Local evidence files | Remote project nodes | Referencing documents |',
             '|---|---:|---:|---|---:|']
    for name,d in records.items():
        lines.append(f'| [{name}](../../experiments/{name}/) | {len(d["code"])} | {len(d["local_evidence"])} | '+
                     ', '.join(d['remote_nodes'])+f' | {len(d["referenced_by"])} |')
    lines += ['', '## Dependency protection', '',
              'Directories are not deleted on the basis of age or absence from a paper table. Earlier training, capture, '
              'runtime and saved-control families are retained whenever imported, linked, cited or required by a retained experiment.', '']
    for name,d in records.items():
        if d['code_dependencies']:
            lines.append(f'- `{name}` uses: '+', '.join(f'`{x}`' for x in d['code_dependencies'])+'.')
    (OUT/'coverage.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'studies':len(records),'remote_nodes':list(remote),
                      'no_local_code':[n for n,d in records.items() if not d['code']],
                      'no_evidence':[n for n,d in records.items() if not d['local_evidence'] and not any(x['evidence'] for x in d['remote_nodes'].values())]}))


if __name__ == '__main__':
    main()
