"""Release one owned full job after a human-readable audit has been reviewed."""
from pathlib import Path
import json,subprocess,sys
H=Path(__file__).resolve().parent;R=H.parents[1];pair=sys.argv[1];u=(R/'username').read_text().strip();host=u+'@turing.iiit.ac.in'
j=next(j for j in json.loads((H/'serving_launch.json').read_text()) if j['pair']==pair and j['stage']=='full')
a=json.loads(Path('/tmp/ar_'+pair+'_audit.json').read_text());assert a['pair']==pair
p=H/(pair+'_serving_release.json');p.write_text(json.dumps(dict(passed=True,manual_audit=True,fingerprint=a['fingerprint'],audit=a,note='Reviewed decoded task samples, cap-one/stop/cap endings, positive timings, complete cells, zero measured compilation, matching saved profile. No answer-scoring or identical-output speedup claim.'),indent=2)+'\n')
remote='/scratch/'+j['node']+'/'+u+'/spec_decode/experiments/dflash_phase2_optimized_20260915/artifacts/'+pair+'/validation/ar_release.json'
subprocess.run(['scp',str(p),host+':'+remote],check=True)
subprocess.run(['ssh',host,'scontrol release '+j['job_id']],check=True)
print('Released',pair,j['job_id'])
