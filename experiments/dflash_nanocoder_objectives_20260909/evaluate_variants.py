from runtime import *
import argparse
import benchmark_safe_r3 as b
import sys
sys.path.insert(0,str(R.parent/'dflash_workload_transfer_20260908'))
import position_metrics
position_metrics.install()
p=argparse.ArgumentParser();p.add_argument('--model-tag',default='full');p.add_argument('--variant',choices=['ar','native','fusion_r56','fusion_svd2','draft_r3','draft_r12','fusion_r224','fusion_full','maps_full'],required=True);p.add_argument('--tag',default='full');p.add_argument('--count',type=int,default=128);p.add_argument('--cap',type=int,default=2048);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
def engine(*args,**kw):
 if a.variant not in ['ar','native']:kw['draft']=R/'exports'/a.model_tag/a.variant
 return llm(*args,**kw)
b.R=R;b.llm=engine;b.request=request;b.rows=lambda split:json.loads((R/'setup'/(('gate_eval.json' if a.tag.startswith('gate_') else 'eval.json') if split=='eval' else 'train.json')).read_text())
a.side=a.variant if a.variant in ['ar','native'] else 'mapped';a.results_tag=a.tag+'_'+a.variant;b.bench(a)
