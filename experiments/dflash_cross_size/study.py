"""Single, read-only-by-default entry point for the non-LoRA study."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
def verify():
 sources=json.loads((R/'provenance/sources.json').read_text())
 for x in sources:
  # Results are regenerated; source snapshots and input provenance remain pinned.
  if x['path']=='results/metrics.json':continue
  assert hashlib.sha256((R/x['path']).read_bytes()).hexdigest()==x['sha256'],x['path']
 d=json.loads((R/'results/metrics.json').read_text());grouped={}
 for x in d['source_files']:
  p=ROOT/x['path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==x['sha256'],p
  for l in p.read_text().splitlines():
   v=json.loads(l);name=v['mode'];key=v['group_id'];dest=grouped.setdefault(name,{})
   assert key not in dest;dest[key]=v
 for n,a in grouped.items():
  assert len(a)==128 and a.keys()==grouped['ar8'].keys(),n
  for k,x in a.items():
   y=grouped['ar8'][k]
   assert all(x[t]==y[t] for t in ['row_id','prompt_ids','output_ids','finish_reason']),(n,k)
   assert x['output_tokens']==len(x['output_ids']) and x['timing_valid']
 assert len(grouped)==22
 print('PASS: 22 pipelines/controls, 128 exact sequences each; source and raw-output SHA-256 checks passed.')
def commands():
 print('''Run only inside an authorized Slurm allocation, using the pinned environment.
The source snapshots retain the recorded artifact layout. These are the stage entry points:
1. Dataset: src/data/prepare_dataset.py (creates the pinned split; refuses overwrite).
2. Generation: src/data/generate_rollouts.py --split train --count 16384 --cap 4096 --rank 0 --world-size 2 (rank 1 separately).
3. Features: artifacts/features/capture.py prepare; then capture.py sample/dense, audit and full 4/full 8 with that family's runtime_r1 on PYTHONPATH and validated gate.
4. Head states: SD_HEAD_CAPTURE=1, src/sweep/capture_head.py 4096 train --count 16384.
5. Fit: src/sweep/train.py <module JSON>; export: src/sweep/export.py <variant JSON>.
6. Evaluate: src/sweep/benchmark_revalidate_r1.py <variant JSON> --split eval --count 128 --cap 2048 --tag <unused tag>.
For steps 4–6 set SD_SWEEP_OUTPUT=/tmp/yashas.kotre/spec_decode/experiments/dflash_ablation_20260906_r2.
Use existing setup/modules and setup/variants JSON through artifacts/sweep. Set PYTHONPATH to the snapshot src/sweep directory so vLLM workers resolve the same imports.
For generation, sparse 32-position fitting, and feature capture, paths are bound to their recorded backing family; see README before executing.
Do not overwrite saved artifacts. A new training/evaluation allocation requires its own bounded validation gate; this command submits nothing.''')
def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['verify','report','list','commands']);a=p.parse_args()
 if a.action=='verify':verify()
 elif a.action=='report':subprocess.run([sys.executable,str(R/'build_report.py')],check=True)
 elif a.action=='commands':commands()
 else:
  for x in json.loads((R/'results/metrics.json').read_text())['rows']:print(x['name'])
if __name__=='__main__':main()
