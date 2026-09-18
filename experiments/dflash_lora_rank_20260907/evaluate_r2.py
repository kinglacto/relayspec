"""Use the validated vLLM benchmark unchanged with the new exported draft weights."""
import argparse
from common import *
import benchmark_safe_r3 as benchmark
def main(a):
 original_llm=benchmark.llm
 def llm(*args,**kwargs):
  kwargs['draft']=R/'exports'/a.tag/a.variant
  return original_llm(*args,**kwargs)
 benchmark.llm=llm
 benchmark.R=R
 benchmark.rows=lambda split:json.loads((OLD/'setup'/f'math_{split}.json').read_text())
 # benchmark uses side=mapped to load a draft export; variant is encoded in the output tag.
 a.side='mapped';a.results_tag=f'{a.output_tag or a.tag}_{a.variant}';benchmark.bench(a)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--variant',choices=None,required=True);p.add_argument('--output-tag',default=None);p.add_argument('--tag',default='full');p.add_argument('--count',type=int,default=128);p.add_argument('--cap',type=int,default=2048);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=2);main(p.parse_args())
