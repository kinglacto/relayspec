"""Publish a full aligned cohort only after all disjoint CPU shards pass."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from contract import *
fp=fingerprint('T4');dest=run('T4')/'alignment';byid={}
for part in range(24):
 m=read(dest/f'part{part}.json');assert m['complete'] and m['fingerprint']==fp and m['parts']==24 and m['part']==part and m['script_sha']==sha(HERE/'feature_capture/prepare_t4.py')
 for r in m['rows']:assert r['id'] not in byid;byid[r['id']]=r
ids=[r['id'] for r in read(HERE/'prompts.json')['rows'][:16384]];assert len(byid)==16384 and set(ids)==set(byid)
put(dest/'manifest.json',dict(complete=True,rows=[byid[i] for i in ids],fingerprint=fp,script_sha=sha(HERE/'feature_capture/prepare_t4.py'),preflight=False));print('Complete16384 aligned records')
