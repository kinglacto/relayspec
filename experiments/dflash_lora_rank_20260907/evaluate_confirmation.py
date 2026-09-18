"""Fresh held-out evaluation; shared validated runtime for base/adapted targets."""
from common import *
import argparse
import benchmark_safe_r3 as benchmark

def main(a):
    orig=benchmark.llm
    def llm(*args,**kwargs):
        if a.variant not in ['ar','original']:kwargs['draft']=R/'exports'/a.model_tag/a.variant
        return orig(*args,**kwargs)
    benchmark.llm=llm;benchmark.R=R
    benchmark.rows=lambda split:json.loads((R/'setup/confirmation_eval.json' if split=='eval' else OLD/'setup/math_train.json').read_text())
    if a.target=='base':benchmark.request=lambda:None
    a.side='ar' if a.variant=='ar' else 'native' if a.variant=='original' else 'mapped'
    a.tag=a.model_tag;a.results_tag=f'{a.output_tag}_{a.target}_{a.model_tag}_{a.variant}'
    benchmark.bench(a)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--variant',required=True);p.add_argument('--target',choices=['base','adapted'],required=True)
    p.add_argument('--model-tag',default='full');p.add_argument('--output-tag',required=True);p.add_argument('--count',type=int,default=128)
    p.add_argument('--cap',type=int,default=2048);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1)
    main(p.parse_args())
