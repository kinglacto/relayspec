"""Package current manuscript dependencies; exclude dormant joint/legacy papers."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import re
P=Path(__file__).resolve().parent
texfiles=set();figures=set()
def walk(name):
 p=P/name
 if p in texfiles:return
 texfiles.add(p);s=p.read_text()
 for child in re.findall(r'\\input\{([^}]+)\}',s):walk(child if child.endswith('.tex') else child+'.tex')
 for fig in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',s):figures.add(P/fig)
walk('main.tex')
files=['references.bib','README.md','build.sh','generate_sweep.py','extra_sweep_tables.py','plot_sweep.py','verify_sweep.py','check_submission.py','package_sweep.py','submission_audit.json','build_history.py','history_format.py','verify_history.py']
with ZipFile(P/'paper_sources.zip','w',ZIP_DEFLATED) as z:
 for p in sorted(texfiles|figures|{P/f for f in files}):z.write(p,str(p.relative_to(P)))
 for root in ['data/sweep','data/history','style']:
  for p in (P/root).rglob('*'):
   if p.is_file() and p.name not in ['official_template.tex','paper_text.txt']:z.write(p,str(p.relative_to(P)))
print('Created paper_sources.zip: active LoRA manuscript sources; no Phase 2 source or figures')
