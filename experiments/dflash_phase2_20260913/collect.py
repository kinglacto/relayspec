"""Pull scientific JSON only from explicit spec_decode roots; preserve conflicts."""
import argparse,shlex,subprocess,sys
from common import *
def main():
 p=argparse.ArgumentParser();p.add_argument('--host',required=True,help='user@turing login host');p.add_argument('--nodes',nargs='+',default=['node08','node09']);a=p.parse_args()
 patterns=['runs/*/summary.json','runs/*/progress.json','measurements/*.json','geometry/*/summary.json','serving_measurements/*.json','probes/*/*/provenance.json','cache/*/summary.json']
 conflicts=[]
 for node in a.nodes:
  assert node in ['node08','node09'];remote=f'/scratch/{node}/yashas.kotre/spec_decode/experiments/{R.name}'
  code='from pathlib import Path;import json;r=Path('+repr(remote)+');print(json.dumps(sorted({str(p.relative_to(r)) for pattern in '+repr(patterns)+' for p in r.glob(pattern) if p.is_file()})))'
  listing=subprocess.check_output(['ssh','-o','ConnectTimeout=20',a.host,'python3 -c '+shlex.quote(code)],text=True,timeout=90)
  for rel in json.loads(listing):
   relative=Path(rel);assert not relative.is_absolute() and '..' not in relative.parts
   snapshot=R/'results'/node/relative;snapshot.parent.mkdir(parents=True,exist_ok=True)
   subprocess.run(['scp','-q',a.host+':'+remote+'/'+rel,str(snapshot)],check=True,timeout=90)
   dest=R/relative;dest.parent.mkdir(parents=True,exist_ok=True)
   if dest.exists() and sha(dest)!=sha(snapshot):
    if dest.name=='progress.json':dest.write_bytes(snapshot.read_bytes())
    else:conflicts.append({'destination':str(dest),'snapshot':str(snapshot)})
   elif not dest.exists():dest.write_bytes(snapshot.read_bytes())
 if conflicts:put(R/'results/collection_conflicts.json',conflicts);raise RuntimeError('Preserved conflicting scientific results; reconcile before aggregation')
 subprocess.run([sys.executable,str(R/'report.py')],check=True)
if __name__=='__main__':main()
