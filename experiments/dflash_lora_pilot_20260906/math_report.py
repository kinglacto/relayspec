import json,time
from pathlib import Path
R=Path(__file__).resolve().parent
out={}
for side in ['ar','native','mapped']:
 p=R/'measurements/full'/f'{side}.json';d=json.loads(p.read_text());assert d['complete'] and len(d['rows'])==128;out[side]=d
ref=out['ar']['rows'];report={}
for side,d in out.items():
 rows=d['rows'];assert [x['group_id'] for x in rows]==[x['group_id'] for x in ref]
 wall=sum(x['seconds'] for x in rows);tokens=sum(len(x['output_ids']) for x in rows)
 report[side]={'seconds':wall,'tokens':tokens,'tokens_per_second':tokens/wall,'ar_wall_speedup':sum(x['seconds'] for x in ref)/wall,'different_outputs_vs_ar':[i for i,(a,b) in enumerate(zip(ref,rows)) if a['output_ids']!=b['output_ids']]}
report['mapped']['native_wall_ratio']=report['native']['seconds']/report['mapped']['seconds']
report['mapped']['native_throughput_ratio']=report['mapped']['tokens_per_second']/report['native']['tokens_per_second']
report['limitations']=['BF16/vLLM adapted deployment; not a replication of the author quantized quality result.','Request-wall speedups and token throughput both reported because output disagreements may change lengths.','No assumption of unchanged accuracy; all raw outputs and disagreement indices retained.']
p=R/'results/math_summary.json';p.parent.mkdir(exist_ok=True);p.write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
