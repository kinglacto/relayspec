"""Mean, residual and full learned correction; identical add-kernel controls."""
from pathlib import Path
import sys,os,json,argparse
R=Path(__file__).resolve().parent;E=R.parent
sys.path.insert(0,str(E/'dflash_lora_pilot_20260906'));sys.path.insert(0,str(E/'dflash_workload_transfer_20260908'))
import benchmark_safe_r3 as b
import position_metrics
position_metrics.install()
p=argparse.ArgumentParser();p.add_argument('--variant',choices=['original','constant','centered','full'],required=True);p.add_argument('--count',type=int,default=8);p.add_argument('--tag',default='probe');a=p.parse_args()
assert os.environ['SD_CONTEXT_SCALE']=={'original':'0','constant':'1','centered':'-1','full':'0'}[a.variant]
orig=b.llm
models=E/'dflash_lora_rank_20260907/exports/full/fusion_r56'
def llm(*args,**kw):
 if a.variant in ['centered','full']:kw['draft']=models
 return orig(*args,**kw)
b.llm=llm;b.R=R
b.rows=lambda split:json.loads((E/'dflash_workload_transfer_20260908/setup/math_eval.json' if split=='eval' else E/'dflash_lora_pilot_20260906/setup/math_train.json').read_text())
a.side='native' if a.variant in ['original','constant'] else 'mapped';a.results_tag='math_'+a.tag+'_'+a.variant;a.cap=2048;a.worker=0;a.workers=1
b.bench(a)
