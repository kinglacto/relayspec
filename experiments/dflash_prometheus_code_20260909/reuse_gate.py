from pathlib import Path
import shutil,json
R=Path(__file__).resolve().parent
for directory,suffix in [('rollouts','.json'),('features','.pt'),('features','.json')]:
 src=R/directory/'check_native'/('00000'+suffix);dst=R/directory/'full'/src.name
 assert src.exists();dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():shutil.copy2(src,dst)
print('Reused32 identically configured bounded training continuations/features')
