from runtime import *
import argparse
import benchmark_safe_r3 as b
sys.path.insert(0,str(R.parent/'dflash_workload_transfer_20260908'))
import position_metrics
position_metrics.install()
p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=int,choices=[8000,15366],required=True);p.add_argument('--length-gate',action='store_true');p.add_argument('--model-tag',default=None);p.add_argument('--variant',required=True);p.add_argument('--tag',default='full');p.add_argument('--count',type=int,default=128);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
def engine(*args,**kw):
 if a.variant not in ['ar','native']:kw['draft']=R/'exports'/DOMAIN/f'seen_{a.checkpoint}'
 return llm(*args,**kw)
def selected(split):
 rows=data(split)
 if split=='eval' and a.length_gate:return [x for x in rows if refs[x['group_id']]['finish_reason']=='length'][:1]
 if split=='eval' and a.tag.startswith('probe'):return [rows[i] for i in json.loads((R/'setup/probe_indices.json').read_text())[DOMAIN]]
 return rows
b.R=R;b.llm=engine;b.request=request;b.rows=selected
refs={x['group_id']:x for x in json.loads((R/'setup'/f'ar_{DOMAIN}.json').read_text())['rows']}
original_put=b.put
def audit_put(path,value):
 original_put(path,value)
 if value.get('rows'):
  row=value['rows'][-1];ref=refs[row['group_id']]
  assert (row['output_ids'],row['finish_reason'])==(ref['output_ids'],ref['finish_reason']),('Quarantine target disagreement',DOMAIN,row['group_id'])
b.put=audit_put
a.cap=8192 if DOMAIN=="kicad" else 2048
a.side=a.variant if a.variant in ["ar","native"] else "mapped";a.results_tag=DOMAIN+"_"+a.tag+"_"+str(a.checkpoint);b.bench(a)
