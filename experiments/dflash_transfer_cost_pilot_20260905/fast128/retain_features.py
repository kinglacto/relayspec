import hashlib,json
from pathlib import Path
R=Path("/tmp/yashas.kotre/spec_decode/experiments/dflash_transfer_cost_pilot_20260905")
files=[]
for split in ["train","dev"]:
 for size in ["4","8"]:
  ps=sorted((R/"features"/split/size).glob("*.pt"))
  assert len(ps)==(128 if split=="train" else 2)
  for p in ps:
   with p.open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
   files.append(dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=digest))
for root in [R/"common/rollouts",R/"common/dataset"]:
 for p in sorted(root.glob("**/*.jsonl")):
  with p.open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
  files.append(dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=digest))
out=R/"features/retention_manifest.json"
tmp=out.with_suffix(".part");tmp.write_text(json.dumps(dict(files=files,total_bytes=sum(x["bytes"] for x in files),automatic_cleanup_allowed=False),indent=2));tmp.replace(out)
print("RETENTION_MANIFEST_COMPLETE",len(files),flush=True)
