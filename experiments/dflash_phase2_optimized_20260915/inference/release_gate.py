"""Audit serving contracts; exact-token equality waived explicitly by user."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from contract import *
pair=sys.argv[1];cells=[];samples=[]
for task in TASKS:
 for n in clients(pair):
  ref="ar" if pair=="T3" else "native"
  paths=[run(pair)/f"preflight_serving/{m}_{task}_c{n}.json" for m in [ref,"mapped"]]
  data=[read(p) for p in paths]
  for d in data:
   assert d["complete"] and d["fingerprint"]==fingerprint(pair)
   assert len(d["rows"])==max(8,n)
   assert "max_num_batched_tokens=32768" in d["before"]["scheduler"]
   assert d["before"]["workers"][0]["device"]=="NVIDIA L40S"
   for r in d["rows"]:
    assert r["output_ids"] and len(r["output_ids"])<=r["cap"]
    assert r["finish_reason"] in ("stop","length")
    assert all(isinstance(x,int) and x>=0 for x in r["output_ids"])
  aa={r["id"]:r for r in data[0]["rows"]};assert len(aa)==len(data[0]["rows"])
  matched=0
  for r in data[1]["rows"]:
   q=aa[r["id"]];assert r["input_ids"]==q["input_ids"] and r["cap"]==q["cap"]
   matched+=r["output_ids"]==q["output_ids"] and r["finish_reason"]==q["finish_reason"]
  cells.append(dict(task=task,clients=n,matched=matched,total=len(aa),jit_events=[d["jit_events"] for d in data],sha=[sha(p) for p in paths]))
  samples.append(dict(task=task,clients=n,rows=[{k:r[k] for k in ["id","cap","finish_reason"]}|dict(output_length=len(r["output_ids"]),first_tokens=r["output_ids"][:12]) for r in data[1]["rows"][:2]]))
print(json.dumps(dict(pair=pair,cells=cells,samples=samples),indent=2))
put(run(pair)/"validation/launch_audit.json",dict(passed=True,fingerprint=fingerprint(pair),cells=cells,samples=samples,exact_match_requirement="User explicitly waived token-disagreement launch blocking on 2026-09-15",timing="Preflight JIT is diagnostic only; full timing wrapper preserves contaminated attempts and repeats after reset, at most three attempts"))
