from runtime import *
import argparse,os
os.environ['SD_LONG']='1'
import benchmark_safe_r3 as b
p=argparse.ArgumentParser();p.add_argument('--tag',default='mixture');p.add_argument('--count',type=int,default=4000);p.add_argument('--cap',type=int,default=16384);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--ar',action='store_true');a=p.parse_args()
def engine():
 e=llm(spec=not a.ar)
 if not a.ar:e.collective_rpc('sd_assert_sharing')
 return e
b.R=R;b.llm=engine;b.request=request
name='generation_gate.json' if a.tag.startswith('gate') else ('mixture_eval.json' if a.tag=='eval_reference' else 'mixture_train.json')
b.rows=lambda split:json.loads((R/'setup'/name).read_text())
b.generate(a)
