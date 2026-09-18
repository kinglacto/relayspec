"""Source-only deployment bundle; deliberately excludes caches, models and logs."""
import tarfile
from common import *
def main():
 roots=[R,ROOT/'experiments/dflash_transformers_20260912/upstream',ROOT/'experiments/dflash_lora_objective_20260907/upstream/SpecForge']
 files=[]
 for root in roots:
  for p in root.rglob('*'):
   if 'validation_audit' in p.parts and 'results' in p.parts:continue
   if p.name=='bundle_manifest.json' or not p.is_file() or p.is_symlink() or any(x in p.parts for x in ['__pycache__','.pytest_cache','.git','cache','runs','runtime_logs','measurements','validation_fits','validation_eval','probes','geometry','serving_exports']):continue
   if p.suffix in ['.py','.json','.md','.sh','.sbatch'] or p.name.startswith('LICENSE'):files.append(p)
 files.append(ROOT/'experiments/dflash_auf32_20260912/objectives.py')
 out=R/'setup/source_bundle.tar.gz'
 with tarfile.open(out,'w:gz') as tar:
  for p in files:tar.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
 put(R/'setup/bundle_manifest.json',{'files':{str(p.relative_to(ROOT)):sha(p) for p in files},'archive_sha256':sha(out),'bytes':out.stat().st_size})
 print(out,out.stat().st_size)
if __name__=='__main__':main()
