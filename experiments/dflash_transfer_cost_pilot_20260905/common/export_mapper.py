import json,time,hashlib,os
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
from safetensors import safe_open
R=Path("/tmp/yashas.kotre/spec_decode/experiments/dflash_transfer_cost_pilot_20260905")
ROOT=R.parents[1]
def main():
 from train_mapper import ContextMapper,relmse
 base=R/"variants/context_linear_16k";out=base/"export"
 assert not out.exists()
 t=time.perf_counter()
 best=torch.load(base/"best.pt",weights_only=True)
 m=ContextMapper().cuda();m.W.data.copy_(best["W"].cuda())
 with torch.no_grad():
  fused=torch.cat([m.fusion[:,i*2560:(i+1)*2560].float() @ m.W[i].float() for i in range(5)],dim=1)
  a=torch.load(R/"features/dev/8/00000.pt",weights_only=True)
  x=torch.cat(a["features"])[:512].cuda()
  with torch.autocast("cuda",dtype=torch.bfloat16):
   z=torch.bmm(x.view(-1,5,4096).transpose(0,1),m.W.transpose(1,2)).transpose(0,1).reshape(-1,12800)
   unfolded=m.norm(torch.nn.functional.linear(z,m.fusion))
   folded=m.norm(torch.nn.functional.linear(x,fused.to(torch.bfloat16)))
  error=relmse(folded,unfolded).item()
  assert error<1e-3,error
 src=ROOT/"model_staging/dflash_qwen3_4b/draft"
 weights=load_file(src/"model.safetensors",device="cpu")
 weights["fc.weight"]=fused.to(torch.bfloat16).cpu().contiguous()
 index=json.loads((ROOT/"model_staging/dflash_qwen3_4b/target/model.safetensors.index.json").read_text())["weight_map"]
 p=ROOT/"model_staging/dflash_qwen3_4b/target"/index["model.embed_tokens.weight"]
 with safe_open(p,framework="pt") as f:weights["embed_tokens.weight"]=f.get_tensor("model.embed_tokens.weight").clone()
 cfg=json.loads((src/"config.json").read_text());cfg["target_hidden_size"]=4096
 cfg["transfer_metadata"]={"type":"context_only_linear","training_examples":16384,"source_draft":"Qwen3-4B-DFlash-b16",
  "input_embedding":"frozen Qwen3-4B","output_head":"tied to frozen Qwen3-4B embedding by runtime_v3",
  "fusion":"F4 @ blockdiag(W_i)","normalization":"original hidden_norm retained"}
 out.mkdir()
 save_file(weights,out/"model.safetensors")
 (out/"config.json").write_text(json.dumps(cfg,indent=2))
 manifest=dict(dev_loss=best["dev_loss"],best_epoch=best["epoch"],folding_relative_mse=error,
  wall_seconds=time.perf_counter()-t,bytes=(out/"model.safetensors").stat().st_size,
  sha256=hashlib.file_digest(open(out/"model.safetensors","rb"),"sha256").hexdigest(),
  slurm_job_id=os.environ.get("SLURM_JOB_ID"))
 (base/"export.json").write_text(json.dumps(manifest,indent=2))
 print("EXPORT_DONE",manifest,flush=True)
if __name__=="__main__":main()
