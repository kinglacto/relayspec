from runtime import *
import argparse
import benchmark_safe_r3 as b
sys.path.insert(0,str(R.parent/'dflash_workload_transfer_20260908'))
import position_metrics
position_metrics.install()
p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=2);p.add_argument('--gate',action='store_true');p.add_argument('--final',action='store_true');p.add_argument('--variant',choices=['adapted'],required=True);p.add_argument('--cap',type=int);p.add_argument('--results-suffix',default='');a=p.parse_args()
data=json.loads((R/'setup'/f'{DOMAIN}_eval.json').read_text());refs={x['group_id']:x for x in json.loads((R/'setup'/f'{DOMAIN}_references.json').read_text())}
if a.gate:data=[x for x in data if x['group_id'] in json.loads((R/'setup'/f'{DOMAIN}_gate_ids.json').read_text())]
def engine(*args,**kw):
 if a.variant=='adapted':kw['draft']=R/'exports'/(('check_' if a.gate and not a.final else '')+DOMAIN+'_'+os.environ['SD_KIND'])/os.environ['SD_KIND']
 if a.variant=='mapper':kw['draft']=(R.parent/'dflash_nanocoder_sampled_auf_20260911/exports/full/fusion_r56') if DOMAIN=='nanocoder' else R.parent/'dflash_auf_scale_20260910/exports'/DOMAIN/'seen_16000'
 return llm(*args,**kw)
b.R=R;b.llm=engine;b.request=request;b.rows=lambda split:data if split=='eval' else json.loads((R/'setup'/f'{DOMAIN}_train.json').read_text())
original=b.put
def audit(path,value):
 original(path,value)
 for x in value.get('rows',[]):
  y=refs[x['group_id']];assert (x['output_ids'],x['finish_reason'])==(y['output_ids'],y['finish_reason']),('QUARANTINE',DOMAIN,x['group_id'])
b.put=audit
a.side='native' if a.variant=='native' else 'mapped';a.tag='full';a.results_tag=DOMAIN+'_'+os.environ['SD_KIND']+'_'+(('final_gate_' if a.final else 'gate_') if a.gate else '')+a.variant+a.results_suffix;a.model_tag=None;a.count=len(data);a.cap=a.cap if a.cap is not None else (8192 if DOMAIN=='kicad' else 2048)
if a.gate:a.workers=1
b.bench(a)
