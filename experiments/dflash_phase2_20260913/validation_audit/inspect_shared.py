from pathlib import Path
import json
root=Path('/tmp/aryama.murthy')
paths=[
 'relayspec-auf-20260911/main-q8-n4096/provenance.json',
 'relayspec-auf-20260911/main-q8-n4096/train.json',
 'relayspec-auf-20260911/main-l3-n4096/part-0/train-generation.json',
 'relayspec-auf-20260911/main-l3-n4096/part-0/train.json',
 'relayspec-auf-20260911/workloads-20260911/provenance.json',
 'handoff-transfer-20260911/cross-full4096',
 'yashas-handoff-20260912/README.md',
]
for name in paths:
 p=root/name
 print('\nFILE',name)
 if not p.exists():print('MISSING');continue
 if p.is_dir():print([str(x.relative_to(root)) for x in p.iterdir()][:40]);continue
 if p.suffix=='.json':
  d=json.loads(p.read_text())
  if isinstance(d,list):print('rows',len(d));print(str(d[:1])[:1700])
  else:print(str(d)[:5000])
 else:print(p.read_text()[:12000])
for name in ['relayspec-auf-20260911/main-l3-n4096/part-0','relayspec-auf-20260911/main-q8-n4096/features','relayspec-auf-20260911/models','relayspec-auf-20260911/workloads-20260911']:
 p=root/name;print('\nTREE',name)
 print([str(x.relative_to(p)) for x in p.glob('*/*')][:55])
for p in (root/'relayspec-auf-20260911/models').glob('*/config.json'):
 print('MODEL',str(p),p.read_text())
