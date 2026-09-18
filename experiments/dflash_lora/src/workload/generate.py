"""Reuse the validated greedy rollout implementation with the base target."""
from common import *
import argparse
import benchmark_safe_r3 as b
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--count',type=int,default=1536);p.add_argument('--cap',type=int,default=4096);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1)
a=p.parse_args();b.R=R;b.rows=lambda split:json.loads((R/f'setup/subtitle/{split}.json').read_text())
from vllm.lora.request import LoRARequest
b.request=lambda:LoRARequest('subtitle',1,str(BASE/'model_staging/qwen3_4b_subtitle_lora_20260908'))
b.generate(a)
