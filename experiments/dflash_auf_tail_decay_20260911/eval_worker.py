import argparse,subprocess,sys,os,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True);a=p.parse_args()
for v in ['hybrid']:
 p=Path(__file__).resolve().parent/'measurements'/(os.environ['SD_DOMAIN']+'_hybrid')/f'mapped_part{a.worker}.json'
 if p.exists() and json.loads(p.read_text()).get('complete'):continue
 subprocess.run([sys.executable,'evaluate.py','--variant',v,'--worker',str(a.worker),'--workers','2'],check=True)
