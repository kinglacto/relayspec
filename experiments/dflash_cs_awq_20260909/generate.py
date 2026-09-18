from runtime import *
import os
os.environ['SD_ROLLOUT']='1'
import argparse
import benchmark_safe_r3 as b
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--count',type=int,default=4096);p.add_argument('--cap',type=int,default=4096);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
b.R=R;b.llm=llm;b.request=request;b.rows=lambda split:json.loads((R/'setup/train.json').read_text());b.generate(a)
