"""Remove only explicit disposable workspace files; save a hashed removal receipt.

Never touches datasets, models, features, checkpoints, saved outputs, upstream
implementations, environments, compilation caches, or any node12 files.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'maintenance/repository_cleanup_20260918'
PRUNE = {'upstream','site-packages','.git','node_modules','envs','venv','.venv',
         'cache','.cache','hf_cache','runtime_515','model_staging','results_backup',
         'node_inventory','documentation_archive','maintenance'}


def candidates(root, local):
    result = []
    for folder, ds, fs in os.walk(root, followlinks=False):
        ds[:] = [d for d in ds if d not in PRUNE and not d.startswith('.venv')
                 and not (Path(folder)/d).is_symlink()]
        for name in fs:
            p = Path(folder)/name
            if p.is_symlink() or not p.is_file():
                continue
            parts = p.relative_to(root).parts
            reason = None
            if '__pycache__' in parts and p.suffix == '.pyc':
                source = p.parent.parent/(name.split('.')[0]+'.py')
                if source.is_file():
                    reason = 'regenerable Python bytecode; source exists'
            elif '.pytest_cache' in parts:
                reason = 'regenerable pytest cache'
            elif local and parts[:3] == ('wheelhouse','sglang-cu129','.tools'):
                reason = 'obsolete local wheel-resolution utility; resolution metadata retained'
            elif local and parts == ('Extension Host.log',):
                reason = 'editor diagnostic log, not experiment evidence'
            elif local and parts[:2] == ('experiments','dflash_qwen3_4b_gsm8k_benchmark_preflight_20260905'):
                reason = 'unused pre-Phase-1 benchmark preflight; no remaining code/report dependency'
            elif local and len(parts)>1 and parts[0]=='paper' and p.suffix in {'.aux','.fls','.fdb_latexmk','.synctex'}:
                reason = 'regenerable LaTeX intermediate; source and PDFs retained'
            if reason:
                result.append({'path':str(p.relative_to(root)), 'bytes':p.stat().st_size,
                               'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'reason':reason})
    return result


def apply(root, records):
    for rec in records:
        p=root/rec['path']
        assert p.resolve().is_relative_to(root.resolve()) and not p.is_symlink()
        assert hashlib.sha256(p.read_bytes()).hexdigest()==rec['sha256']
        p.unlink()
    # Only remove now-empty parent directories of the removed disposable files.
    parents = {parent for r in records for parent in (root/r['path']).parents
               if parent != root and parent.is_relative_to(root)}
    for p in sorted(parents,key=lambda p:len(p.parts),reverse=True):
        try:
            p.rmdir()
        except OSError:
            pass


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--apply',action='store_true')
    parser.add_argument('--remote',action='store_true')
    args=parser.parse_args()
    receipt_name = ('remote' if args.remote else 'local')+'_cleanup.json'
    if args.apply and (OUT/receipt_name).exists():
        raise RuntimeError('Cleanup receipt already exists; refusing a second destructive pass')
    if args.remote:
        source=Path(__file__).read_text().split('def main():')[0]
        # Supply explicit globals rather than deriving a workspace from stdin.
        source=source.replace("ROOT = Path(__file__).resolve().parents[1]", "ROOT = Path('/nonexistent')")
        code=source+'''\nreceipts={}
for node in ['node06','node07','node08','node09']:
 root=Path('/scratch')/node/'yashas.kotre/spec_decode'
 if not root.is_dir():continue
 records=candidates(root,False)
 receipts[node]={'root':str(root),'files':records}
 if APPLY:apply(root,records)
print(json.dumps(receipts))
'''.replace('APPLY',repr(args.apply))
        # Read-only scheduler check: never cancel, suspend or requeue anyone.
        queue=subprocess.check_output(['ssh','-o','BatchMode=yes','yashas.kotre@turing.iiit.ac.in',
                                       'squeue -u yashas.kotre -h -o "%i %T %N"'],text=True)
        if args.apply and queue.strip():
            raise RuntimeError('Account has queued/running work; defer remote cache cleanup: '+queue)
        result=subprocess.run(['ssh','-o','BatchMode=yes','yashas.kotre@turing.iiit.ac.in','python3 -'],
                              input=code,text=True,capture_output=True,check=True)
        receipt=json.loads(result.stdout)
        name='remote_cleanup' if args.apply else 'remote_cleanup_plan'
    else:
        records=candidates(ROOT,True)
        receipt={'root':str(ROOT),'files':records}
        if args.apply:apply(ROOT,records)
        name='local_cleanup' if args.apply else 'local_cleanup_plan'
    OUT.mkdir(parents=True,exist_ok=True)
    dest=OUT/(name+'.json')
    if args.apply and dest.exists():
        raise RuntimeError('Receipt already exists; do not overwrite a previous cleanup receipt')
    dest.write_text(json.dumps(receipt,indent=2)+'\n')
    groups=receipt.values() if args.remote else [receipt]
    print(name,[(len(g['files']),sum(x['bytes'] for x in g['files'])) for g in groups])


if __name__=='__main__':
    main()
