from pathlib import Path
import os,shutil,json
R=Path(__file__).resolve().parent;d=os.environ['SD_DOMAIN'];dst=Path('/home')/os.environ['USER']/'spec_decode/experiments'/R.name
for src in [R/'measurements'/f'{d}_body',R/'modules'/d/'body_r16/summary.json']:
 out=dst/src.relative_to(R);out.parent.mkdir(parents=True,exist_ok=True)
 if src.is_dir():shutil.copytree(src,out,dirs_exist_ok=True)
 else:shutil.copy2(src,out)
print('Published final measurements and training metadata',d)
