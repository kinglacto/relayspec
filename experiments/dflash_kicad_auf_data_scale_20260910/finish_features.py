from common import *
count=0
for p in sorted((R/'rollouts/full').glob('*.json')):
 dst=R/'features/full'/p.with_suffix('.pt').name
 assert dst.exists() and dst.stat().st_size>0
 manifest=dst.with_suffix('.json')
 if dst.is_symlink():manifest=dst.resolve().with_suffix('.json')
 meta=json.loads(manifest.read_text());assert meta['source_sha256']==sha(p)
 count+=len(json.loads(p.read_text())['rows'])
assert count==15366
put(R/'results/features_complete.json',{'complete':True,'unique_examples':count,'capture_gate':json.loads((R/'validation/features.json').read_text()),'source_checks':'all shard rollout hashes matched'})
print('FEATURES_COMPLETE',count)
