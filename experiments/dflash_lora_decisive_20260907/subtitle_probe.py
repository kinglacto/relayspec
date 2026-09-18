from common import *
import argparse
import benchmark_safe_r3 as b
from vllm.lora.request import LoRARequest
p=argparse.ArgumentParser();p.add_argument('--variant',choices=['ar','original'],required=True);p.add_argument('--target',choices=['base','subtitle'],required=True);p.add_argument('--count',type=int,default=8);p.add_argument('--cap',type=int,default=2048);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
b.R=R;b.rows=lambda split:json.loads((R/f'setup/subtitle/{split}.json').read_text());b.request=(lambda:None) if a.target=='base' else lambda:LoRARequest('subtitle',1,str(BASE/'model_staging/qwen3_4b_subtitle_lora_20260908'))
a.side='ar' if a.variant=='ar' else 'native';a.tag='subtitlecheck';a.results_tag=f'subtitlecheck_{a.target}_{a.variant}'
b.bench(a)
