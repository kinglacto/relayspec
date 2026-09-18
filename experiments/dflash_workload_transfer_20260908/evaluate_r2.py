from common import *
import argparse
import benchmark_safe_r3 as b
from vllm.lora.request import LoRARequest
import position_metrics
position_metrics.install()
p=argparse.ArgumentParser();p.add_argument('--workload',choices=['math','subtitle'],required=True);p.add_argument('--target',choices=['math','subtitle','base'],required=True);p.add_argument('--variant',required=True);p.add_argument('--tag',default='full');p.add_argument('--model-tag',default=None);p.add_argument('--count',type=int,default=128);p.add_argument('--cap',type=int,default=2048);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
rank=R.parent/'dflash_lora_rank_20260907'
models={'math_fusion':rank/'exports/full/fusion_r56','math_body':rank/'exports/full/draft_r3','math_rank2':rank/'exports/full/fusion_svd2_from_r56','subtitle_fusion':R/f'exports/{a.model_tag or a.tag}/fusion_r56','subtitle_body':R/f'exports/{a.model_tag or a.tag}/draft_r3','subtitle_rank2':R/f'exports/{a.model_tag or a.tag}/fusion_svd2'}
orig=b.llm
def llm(*args,**kw):
 if a.variant in models:kw['draft']=models[a.variant]
 return orig(*args,**kw)
b.llm=llm;b.R=R
b.rows=lambda split:json.loads((R/'setup/math_eval.json' if split=='eval' else OLD/'setup/math_train.json').read_text()) if a.workload=='math' else json.loads((R/f'setup/subtitle/{split}.json').read_text())
if a.target=='base':b.request=lambda:None
elif a.target=='subtitle':b.request=lambda:LoRARequest('subtitle',1,str(BASE/'model_staging/qwen3_4b_subtitle_lora_20260908'))
a.side='ar' if a.variant=='ar' else 'native' if a.variant=='original' else 'mapped';a.results_tag=f'{a.tag}_{a.workload}_{a.target}_{a.variant}'
b.bench(a)
