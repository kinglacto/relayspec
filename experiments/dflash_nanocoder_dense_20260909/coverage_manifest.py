"""Record the expected dense label budget for each immutable cached rollout."""
from pathlib import Path
import csv,json
R=Path(__file__).resolve().parent
source=R.parent/'dflash_nanocoder_scale_20260909/rollouts/expanded'
R.joinpath('results').mkdir(exist_ok=True)
seen=set();total=0;blocks=0
with (R/'results/coverage.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['group_id','response_tokens','labels_per_epoch','blocks_per_epoch'])
    for p in sorted(source.glob('*.json')):
        for row in json.loads(p.read_text())['rows']:
            gid=row['group_id'];n=len(row['output_ids']);assert gid not in seen and n>=2
            seen.add(gid);b=(n-1+14)//15;total+=n-1;blocks+=b
            w.writerow([gid,n,n-1,b])
assert len(seen)==18016 and total==5242556
(R/'results/coverage.json').write_text(json.dumps({'examples':len(seen),'labels_per_epoch':total,'labels_three_epochs':total*3,'blocks_per_epoch':blocks,'first_response_token':'Clean anchor, not a supervised draft prediction'},indent=2)+'\n')
print('Dense coverage:',len(seen),'examples;',total,'labels per epoch;',blocks,'blocks per epoch')
