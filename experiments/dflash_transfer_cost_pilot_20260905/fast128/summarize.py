import sys,json,datetime
from pathlib import Path
import numpy as np
R=Path("/tmp/yashas.kotre/spec_decode/experiments/dflash_transfer_cost_pilot_20260905")
sys.path.insert(0,str(R/"common"))
from summarize_pilot import paired,accounting
def read(p):return json.loads(p.read_text())
def main():
 modes=["ar4","native4","ar8","native8","naive","mapped"]
 account=accounting();data={};missing=[]
 for m in modes:
  p=R/"evaluation/fast128"/(m+"-r0.jsonl")
  if not p.exists():missing.append(str(p.relative_to(R)));continue
  a=[json.loads(x) for x in p.read_text().splitlines()]
  if len(a)!=128:missing.append(m+": expected128 records");continue
  assert all(x["timing_valid"] and x["wall_seconds"]>0 for x in a)
  data[m]=a
 for f in ["variants/context_linear_16k/summary.json","variants/context_linear_16k/export.json","validation/mapped_contract.json","validation/interface_cost.json"]:
  if not (R/f).exists():missing.append(f)
 if missing:
  result=dict(status="incomplete",missing=missing,accounting=account)
  (R/"evaluation/pilot_summary.json").write_text(json.dumps(result,indent=2))
  state=read(R/"state.json");state.update(phase="incomplete",missing=missing);(R/"state.json").write_text(json.dumps(state,indent=2))
  raise SystemExit(2)
 assert read(R/"validation/mapped_contract.json")["passed"]
 metrics={}
 for m,a in data.items():
  times=[x["wall_seconds"] for x in a];tokens=sum(x["output_tokens"] for x in a)
  metrics[m]=dict(examples=128,total_request_seconds=sum(times),output_tokens=tokens,
   tokens_per_second=tokens/sum(times),p50_seconds=float(np.quantile(times,.5)),p95_seconds=float(np.quantile(times,.95)),
   mean_ttft_seconds=float(np.mean([x["metrics"]["first_token_latency"] for x in a])),
   truncation_fraction=sum(x["finish_reason"]=="length" for x in a)/128,
   cold_requests_retried=sum(x["cold_wall_seconds"] is not None for x in a))
  p=R/"evaluation/fast128"/(m+"-r0.summary.json")
  if p.exists():
   s=read(p);assert s["timing_valid"]
   before={x["name"]:x.get("value") for x in s["metrics_before"]}
   after={x["name"]:x.get("value") for x in s["metrics_after"]}
   delta=lambda k:after.get("vllm:"+k,0)-before.get("vllm:"+k,0)
   accepted=delta("spec_decode_num_accepted_tokens");proposed=delta("spec_decode_num_draft_tokens");drafts=delta("spec_decode_num_drafts")
   metrics[m].update(setup_seconds=s["setup_wall_seconds"],warmup_seconds=s["warmup_wall_seconds"],
    gpu_stats=s["gpu_after"],acceptance=accepted/proposed if proposed else None,
    accepted_plus_bonus_per_iteration=1+accepted/drafts if drafts else None,
    acceptance_includes_cold_retries=bool(metrics[m]["cold_requests_retried"]))
  else:
   metrics[m].update(setup_seconds=None,warmup_seconds=None,gpu_stats=None,
    provenance=read(R/"evaluation/fast128"/(m+"-r0.provenance.json")))
 comparisons={m:paired(data["ar4" if m=="native4" else "ar8"],data[m]) for m in ["native4","native8","naive","mapped"]}
 comparisons["mapped_vs_naive"]=paired(data["naive"],data["mapped"])
 discrepancies=[]
 for m in ["native4","native8","naive","mapped"]:
  for a,b in zip(data["ar4" if m=="native4" else "ar8"],data[m]):
   if a["output_ids"]==b["output_ids"]:continue
   i=next((i for i,(x,y) in enumerate(zip(a["output_ids"],b["output_ids"])) if x!=y),min(a["output_tokens"],b["output_tokens"]))
   discrepancies.append(dict(mode=m,group_id=a["group_id"],position=i,status="output disagreement; no automatic accuracy label"))
 (R/"evaluation/fast128/disagreements.json").write_text(json.dumps(discrepancies,indent=2))
 roll=[read(p) for p in (R/"common/rollouts").rglob("*.meta.json")]
 feat=[read(p) for p in (R/"features").rglob("*.meta.json")]
 fit=read(R/"variants/context_linear_16k/summary.json");export=read(R/"variants/context_linear_16k/export.json")
 stage=dict(rollout_seconds=sum(x["generation_wall_seconds"] for x in roll),
  capture_seconds=sum(x["capture_wall_seconds"] for x in feat),feature_write_seconds=sum(x["write_wall_seconds"] for x in feat),
  feature_bytes=sum(x["bytes"] for x in feat),fit=fit,export=export,
  note="These stage timers exclude some setup; Slurm accounting includes setup, cancellations, diagnostics and idle barriers.")
 costs=read(R/"validation/interface_cost.json")["results"]
 kernels=dict(C=3552*max(x["mean_step_seconds"] for x in costs if x["interface"].startswith("C")),
  E=1776*max(x["mean_step_seconds"] for x in costs if x["interface"]=="E"),
  H=26640*max(x["mean_step_seconds"] for x in costs if x["interface"]=="H"))
 sec={m:metrics[m]["total_request_seconds"]/128 for m in modes}
 shared=stage["rollout_seconds"]+stage["capture_seconds"]+stage["feature_write_seconds"]
 final=sum(sec[m] for m in ["ar8","native8","naive"])+2*sec["mapped"]
 dev=[28*256*min(sec["naive"],sec["mapped"]),28*256*max(sec["naive"],sec["mapped"])*1.5]
 forecast=dict(training_kernel_seconds=kernels,dev_28_variants_seconds_range=dev,
  original_plan_final_1024x3_seconds=final*3072,small_final128_seconds=final*128,
  original_plan_measured_component_gpu_hours_range=[(shared+sum(kernels.values())+x+final*3072)/3600 for x in dev],
  exclusions=["H-state capture unmeasured","unimplemented serving variants","extra setup/recovery"],
  assumptions=["E uses32 sampled positions/problem","shared C/E/H modules reused","one seed, max3epochs",
   "two mapped finalists approximated with measured C-only speed; not a confidence bound"])
 result=dict(status="complete",eval_examples=128,repetitions=1,training_examples=16384,
  metrics=metrics,comparisons=comparisons,stages=stage,forecast=forecast,accounting=account,
  correctness="Actual-logit greedy verification checked; BF16 execution differences retained. No unchanged task-accuracy claim.",
  timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 (R/"evaluation/pilot_summary.json").write_text(json.dumps(result,indent=2))
 lines=["# Qwen3 transfer pilot:128-prompt evaluation","",
 "One16,384-example context-only mapper fit; vLLM0.28.0+cu129, thinking disabled, greedyBF16,512-token cap, concurrency1. Native4B/native8B and cached naive transfer included.",
 "","| Pipeline | tok/s | Wall speedup |95% paired CI | Token-normalized speedup |","|---|---:|---:|---:|---:|"]
 for m in modes:
  c=comparisons.get(m);ci=c["wall_ci95"] if c else [1,1]
  lines.append(f'| {m} | {metrics[m]["tokens_per_second"]:.2f} | {c["wall_speedup"] if c else 1:.3f}x | {ci[0]:.3f}–{ci[1]:.3f} | {c["token_normalized_speedup"] if c else 1:.3f}x |')
 lines+=["","Native4 uses AR4 as reference; other speculative pipelines use AR8. AR controls reuse the first128 completed measurements from the interrupted larger evaluation; aggregate setup/memory measurements are unavailable for those two controls.",
 "","The five linear context maps are folded into one fusion at export. Targets, drafter, source embeddings/head and source norm remain frozen. Best dev loss: "+str(fit["best_dev_loss"])+".",
 "","BF16 outputs are not bitwise identical across separate executions. Independent greedy verifier audits passed; no math-accuracy equivalence is claimed.",
 "","Total allocated GPU-hours including cancelled work: "+str(account["total_charged_gpu_hours"])+". Stage costs and the larger-plan forecast are in pilot_summary.json. H-state capture and new serving variants remain unmeasured.",
 "","Artifacts: "+str(R)+". Code is mirrored in the local repository. Runtime data/checkpoints remain node12 scratch."]
 (R/"evaluation/pilot_report.md").write_text("\n".join(lines)+"\n")
 state=read(R/"state.json");state.update(phase="complete",summary="evaluation/pilot_summary.json",report="evaluation/pilot_report.md")
 (R/"state.json").write_text(json.dumps(state,indent=2));print("PILOT_COMPLETE",json.dumps(comparisons))
if __name__=="__main__":main()
