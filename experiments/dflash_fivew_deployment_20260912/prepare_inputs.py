"""Reuse the established workload and frozen router; no prompt regeneration."""
from pathlib import Path
import argparse,shutil,json,hashlib
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);a=p.parse_args();src=a.source/'setup';(R/'setup').mkdir(exist_ok=True)
for name in ['systems.json','router','requests_oracle_trial0.json','requests_learned_trial0.json']:
 q=src/name;assert q.exists(),q
 if q.is_dir():shutil.copytree(q,R/'setup'/name,dirs_exist_ok=True)
 else:shutil.copy2(q,R/'setup'/name)
report={}
for policy in ['oracle','learned']:
 q=R/'setup'/f'requests_{policy}_trial0.json';d=json.loads(q.read_text());rows=d['full'];assert len(rows)==384
 assert all(sum(x.get('source_domain',x['domain'])==i for x in rows)==128 for i in range(3))
 assert all('reference_ids' in x and 'reference_finish' in x for x in rows)
 report[policy]={'sha256':hashlib.sha256(q.read_bytes()).hexdigest(),'count':len(rows),'routing_accuracy':sum(x['domain']==x.get('source_domain',x['domain']) for x in rows)/len(rows)}
(R/'setup/workload_provenance.json').write_text(json.dumps({'source':str(src),'policies':report},indent=2))
