"""Accelerate verified LoRA-target rollouts with native DFlash; same teacher tokens."""
from runtime_r2 import *
import os,argparse
os.environ['SD_ROLLOUT']='1'
import benchmark_safe_r3 as b
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--count',type=int,default=4096);p.add_argument('--cap',type=int,default=4096);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
def engine():
 e=llm(spec=True);e.collective_rpc('sd_assert_sharing');return e
b.R=R;b.llm=engine;b.request=request;b.rows=lambda split:json.loads((R/'setup'/('check_train.json' if a.tag=='check' else 'generation_train.json')).read_text());b.generate(a)
