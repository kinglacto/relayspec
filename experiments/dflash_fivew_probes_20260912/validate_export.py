"""CPU export invariants; dynamic hook requires a separate GPU numerical/graph audit."""
import argparse,json,torch
from pathlib import Path
from safetensors.torch import load_file
from probes import digest,put
p=argparse.ArgumentParser();p.add_argument('--export',required=True);a=p.parse_args();out=Path(a.export)
meta=json.loads((out/'provenance.json').read_text());assert digest(out/'model.safetensors')==meta['export_sha256']
# Resolve the native source through any immutable auxiliary symlink.
native=Path(meta['native_weights'])
assert digest(native)==meta['native_sha256']
x=load_file(str(out/'model.safetensors'));n=load_file(str(native));assert x.keys()==n.keys()
for k in x:
 assert torch.isfinite(x[k]).all(),k
 if k!='fc.weight':assert torch.equal(x[k],n[k]),('Frozen weight changed',k)
assert x['fc.weight'].shape==n['fc.weight'].shape
put(out/'export_validation.json',{'passed':True,'sha256':meta['export_sha256'],'frozen_weights_identical':True})
