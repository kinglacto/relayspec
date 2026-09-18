from pathlib import Path
import json
R=Path(__file__).resolve().parent;order=[r['group_id'] for r in json.loads((R/'setup/eval.json').read_text())]
for tag,v in [('matched','native'),('uniform','fusion_r56'),('decay7','fusion_r56'),('auf','fusion_r56')]:
 side='native' if v=='native' else 'mapped';folder=R/'measurements'/f'{tag}_{v}';parts=[json.loads(p.read_text()) for p in folder.glob(side+'_part*.json')];assert len(parts)==4 and all(p['complete'] for p in parts)
 rows=[r for p in parts for r in p['rows']];idx={r['group_id']:r for r in rows};assert len(rows)==len(idx)==128 and set(idx)==set(order)
 (folder/(side+'.json')).write_text(json.dumps({'complete':True,'rows':[idx[i] for i in order],'setup_and_warmup_seconds':sum(p['setup_and_warmup_seconds'] for p in parts),'workers':4},indent=2)+'\n')
