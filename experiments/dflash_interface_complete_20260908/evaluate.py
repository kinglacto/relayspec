from runtime import *
import argparse
import benchmark_safe_r3 as b
sys.path.insert(0,str(R.parent/'dflash_workload_transfer_20260908'))
import position_metrics
position_metrics.install()
p=argparse.ArgumentParser();p.add_argument('--model-tag',default=None);p.add_argument('--variant',required=True);p.add_argument('--tag',default='full');p.add_argument('--count',type=int,default=128);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
def engine(*args,**kw):
 if a.variant not in ['ar','native']:kw['draft']=R/'exports'/(a.model_tag or DOMAIN+'_s42')/a.variant
 return llm(*args,**kw)
def selected(split):
 rows=data(split)
 if split=='eval' and a.tag.startswith('probe'):return [rows[i] for i in json.loads((R/'setup/probe_indices.json').read_text())[DOMAIN]]
 return rows
b.R=R;b.llm=engine;b.request=request;b.rows=selected
a.cap=8192 if DOMAIN=="kicad" else 2048
a.side=a.variant if a.variant in ["ar","native"] else "mapped";a.results_tag=DOMAIN+"_"+a.tag+"_"+a.variant;b.bench(a)
