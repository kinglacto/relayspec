from pathlib import Path
import json,argparse
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--measurement',required=True);p.add_argument('--reference',required=True);p.add_argument('--output',required=True);a=p.parse_args()
x=json.loads(Path(a.measurement).read_text());ref=json.loads(Path(a.reference).read_text());rows=ref['rows'] if isinstance(ref,dict) else ref;idx={r['group_id']:r for r in rows};bad=[]
assert x['complete'] and x['rows']
for r in x['rows']:
 b=idx[r['group_id']]
 if (r['output_ids'],r['finish_reason'])!=(b['output_ids'],b['finish_reason']):bad.append(r['group_id'])
p=R/a.output;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps({'passed':not bad,'requests':len(x['rows']),'disagreements':bad},indent=2)+'\n')
assert not bad,('Quarantine mismatching outputs',bad)
