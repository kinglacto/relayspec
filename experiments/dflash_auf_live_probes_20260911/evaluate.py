from runtime import *
import argparse
import benchmark_safe_r3 as b
sys.path.insert(0,str(R.parent/'dflash_workload_transfer_20260908'))
import position_metrics
position_metrics.install()
p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--gate',action='store_true');p.add_argument('--variant',required=True);a=p.parse_args()
data=json.loads((R/'setup'/f'{DOMAIN}_eval.json').read_text());refs={x['group_id']:x for x in json.loads((R/'setup'/f'{DOMAIN}_references.json').read_text())}
if a.gate:
 # Covers short EOS and longest/capped reference, independent of intervention quality.
 ordered=sorted(data,key=lambda x:len(refs[x['group_id']]['output_ids']));data=[ordered[0],ordered[-1]]
os.environ['SD_PROBE_MODE']=a.variant if a.variant in ['radial','tangent'] else 'constant'
def engine(*args,**kw):
 kw['draft']=R/'exports'/DOMAIN/a.variant
 return llm(*args,**kw)
b.R=R;b.llm=engine;b.request=request;b.rows=lambda split:data if split=='eval' else json.loads((R/'setup'/f'{DOMAIN}_train.json').read_text())
original=b.put
def audit(path,value):
 for x in value.get('rows',[]):
  y=refs[x['group_id']]
  if (x['output_ids'],x['finish_reason'])!=(y['output_ids'],y['finish_reason']):
   original(R/'validation'/f'QUARANTINE_{DOMAIN}_{a.variant}.json',value)
   raise AssertionError(('TOKEN_MISMATCH',DOMAIN,a.variant,x['group_id']))
 original(path,value)
b.put=audit
a.side='mapped';a.tag='full';a.results_tag=DOMAIN+'_'+('gate_' if a.gate else '')+a.variant;a.model_tag=None;a.count=len(data);a.cap=8192 if DOMAIN=='kicad' else 2048
if a.gate:a.workers=1
b.bench(a)
