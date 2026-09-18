"""Reuse the exact checked first32 LoRA-AR rollouts/features; no duplicate decode."""
from common import *
import os
expected=[x['group_id'] for x in json.loads((R/'setup/train.json').read_text())[:32]]
a=R/'rollouts/check_native/00000.json';assert [x['group_id'] for x in json.loads(a.read_text())['rows']]==expected
for src,dst in [(a,R/'rollouts/full/00000.json'),(R/'features/check_native/00000.pt',R/'features/full/00000.pt'),(R/'features/check_native/00000.json',R/'features/full/00000.json')]:
 dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():os.link(src,dst)
 else:assert sha(src)==sha(dst)
