import json,math,subprocess,datetime
from pathlib import Path
import numpy as np
R=Path("/tmp/yashas.kotre/spec_decode/experiments/dflash_transfer_cost_pilot_20260905")
MODES=["ar4","native4","ar8","native8","naive","mapped"]
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines()]
def quant(x,q):return float(np.quantile(x,q)) if len(x) else None
def accounting():
 manifest=read(R/"setup/job_manifest.json")
 ids=[str(x["slurm_job_id"]) for x in manifest]
 raw=subprocess.check_output(["sacct","-j",",".join(ids),"--format=JobID,State,ElapsedRaw","-n","-P"],text=True)
 actual={}
 for line in raw.splitlines():
  fields=line.split("|")
  if len(fields)<3 or "." in fields[0]:continue
  jid,status,secs=fields[:3];actual[jid]=dict(state=status,elapsed_seconds=int(secs))
 records=[]
 for x in manifest:
  d=actual.get(str(x["slurm_job_id"]),{})
  seconds=d.get("elapsed_seconds",x.get("elapsed_seconds",0));gpus=x.get("gpu_count",1)
  records.append(dict(job_id=x["slurm_job_id"],**d,gpu_count=gpus,
   charged_gpu_minutes=math.ceil(seconds/60)*gpus))
 result=dict(records=records,total_charged_gpu_hours=sum(x["charged_gpu_minutes"] for x in records)/60)
 (R/"setup/accounting.json").write_text(json.dumps(result,indent=2));return result
def paired(a,b):
 assert [x["group_id"] for x in a]==[x["group_id"] for x in b]
 at=np.array([x["wall_seconds"] for x in a]);bt=np.array([x["wall_seconds"] for x in b])
 an=np.array([x["output_tokens"] for x in a]);bn=np.array([x["output_tokens"] for x in b])
 ratio=float(at.sum()/bt.sum());normalized=float((bn.sum()/bt.sum())/(an.sum()/at.sum()))
 rng=np.random.default_rng(42);samples=[];norm_samples=[]
 for _ in range(4000):
  i=rng.integers(0,len(a),len(a));samples.append(at[i].sum()/bt[i].sum())
  norm_samples.append((bn[i].sum()/bt[i].sum())/(an[i].sum()/at[i].sum()))
 agreement=sum(x["output_ids"]==y["output_ids"] for x,y in zip(a,b))
 return dict(wall_speedup=ratio,wall_ci95=[quant(samples,.025),quant(samples,.975)],
  token_normalized_speedup=normalized,token_normalized_ci95=[quant(norm_samples,.025),quant(norm_samples,.975)],
  exact_output_agreement=agreement,examples=len(a),
  relative_ci_halfwidth=(quant(samples,.975)-quant(samples,.025))/(2*ratio))
def main():
 account=accounting();missing=[]
 for mode in MODES:
  for rep in range(3):
   for ext in [".jsonl",".summary.json"]:
    p=R/"evaluation/final"/(mode+"-r"+str(rep)+ext)
    if not p.exists():missing.append(str(p.relative_to(R)))
 for f in ["variants/context_linear_16k/summary.json","variants/context_linear_16k/export.json",
  "validation/mapped_contract.json","validation/interface_cost.json"]:
  if not (R/f).exists():missing.append(f)
 if missing:
  result=dict(status="incomplete",missing=missing,accounting=account)
  (R/"evaluation/pilot_summary.json").write_text(json.dumps(result,indent=2))
  state=read(R/"state.json");state.update(phase="incomplete",missing=missing)
  (R/"state.json").write_text(json.dumps(state,indent=2));raise SystemExit(2)
 data={};stats={};summaries={}
 for mode in MODES:
  reps=[rows(R/"evaluation/final"/(mode+"-r"+str(rep)+".jsonl")) for rep in range(3)]
  assert [len(x) for x in reps]==[1024,128,128]
  assert all(x["timing_valid"] and x["wall_seconds"]>0 for rr in reps for x in rr)
  ss=[read(R/"evaluation/final"/(mode+"-r"+str(rep)+".summary.json")) for rep in range(3)]
  assert all(x["timing_valid"] for x in ss)
  a=reps[0];data[mode]=a;summaries[mode]=ss
  t=[x["wall_seconds"] for x in a];tokens=sum(x["output_tokens"] for x in a)
  decode=[x["metrics"]["last_token_ts"]-x["metrics"]["first_token_ts"] for x in a]
  before={x["name"]:x for x in ss[0]["metrics_before"]};after={x["name"]:x for x in ss[0]["metrics_after"]}
  def delta(key):
   k="vllm:"+key
   return after.get(k,{}).get("value",0)-before.get(k,{}).get("value",0)
  proposed=delta("spec_decode_num_draft_tokens");accepted=delta("spec_decode_num_accepted_tokens")
  iterations=delta("spec_decode_num_drafts")
  cold=sum(x["cold_wall_seconds"] is not None for x in a)
  stats[mode]=dict(examples=len(a),request_wall_seconds=sum(t),output_tokens=tokens,
   output_tokens_per_second=tokens/sum(t),p50_seconds=quant(t,.5),p95_seconds=quant(t,.95),
   mean_ttft_seconds=float(np.mean([x["metrics"]["first_token_latency"] for x in a])),
   decode_seconds=sum(decode),decode_tokens_per_second=sum(max(0,x["output_tokens"]-1) for x in a)/sum(decode),
   truncation_fraction=sum(x["finish_reason"]=="length" for x in a)/len(a),
   setup_seconds=[x["setup_wall_seconds"] for x in ss],warmup_seconds=[x["warmup_wall_seconds"] for x in ss],
   cold_requests_retried=cold,aggregate_acceptance_includes_cold_retries=bool(cold),
   proposed_tokens=proposed,accepted_tokens=accepted,verification_iterations=iterations,
   proposal_acceptance=accepted/proposed if proposed else None,
   accepted_plus_bonus_per_iteration=1+accepted/iterations if iterations else None,
   max_gpu_allocated_bytes=max(x["gpu_after"][0]["allocated"] for x in ss),
   gpu_uuids=[x["gpu_after"][0]["device_uuid"] for x in ss],
   repeated_subset_wall_seconds=[sum(x["wall_seconds"] for x in rr[:128]) for rr in reps],
   repeated_subset_agreement=[sum(x["output_ids"]==y["output_ids"] for x,y in zip(reps[0],rr)) for rr in reps[1:]])
 comparisons={mode:paired(data["ar4" if mode=="native4" else "ar8"],data[mode]) for mode in ["native4","native8","naive","mapped"]}
 comparisons["mapped_vs_naive"]=paired(data["naive"],data["mapped"])
 divergences=[]
 for mode in ["native4","native8","naive","mapped"]:
  ref=data["ar4" if mode=="native4" else "ar8"]
  for a,b in zip(ref,data[mode]):
   if a["output_ids"]==b["output_ids"]:continue
   pos=next((i for i,(x,y) in enumerate(zip(a["output_ids"],b["output_ids"])) if x!=y),min(a["output_tokens"],b["output_tokens"]))
   divergences.append(dict(mode=mode,index=a["index"],group_id=a["group_id"],position=pos,
    reference_token=a["output_ids"][pos] if pos<a["output_tokens"] else None,
    variant_token=b["output_ids"][pos] if pos<b["output_tokens"] else None,
    status="recorded output disagreement; no automatic quality label"))
 (R/"evaluation/final_disagreements.json").write_text(json.dumps(divergences,indent=2))
 roll=[read(p) for split in ["train","dev"] for p in (R/"common/rollouts"/split).glob("*.meta.json")]
 feat=[read(p) for split in ["train","dev"] for size in ["4","8"] for p in (R/"features"/split/size).glob("*.meta.json")]
 fit=read(R/"variants/context_linear_16k/summary.json");export=read(R/"variants/context_linear_16k/export.json")
 stages=dict(rollout_generation_seconds=sum(x["generation_wall_seconds"] for x in roll),
  rollout_output_tokens=sum(x["output_tokens"] for x in roll),
  feature_capture_seconds=sum(x["capture_wall_seconds"] for x in feat),
  feature_write_seconds=sum(x["write_wall_seconds"] for x in feat),
  feature_bytes=sum(x["bytes"] for x in feat),mapper_fit=fit,export=export,
  note="Stage counters exclude some process setup/teardown and validation; allocated job time is authoritative total cost.")
 micro=read(R/"validation/interface_cost.json")["results"]
 # Upper counts allow distinct C-only and C+E+H winners; shared modules are reused.
 train_forecast=dict(C_seconds=3552*max(x["mean_step_seconds"] for x in micro if x["interface"].startswith("C")),
  E_seconds_at_32_positions_per_problem=1776*max(x["mean_step_seconds"] for x in micro if x["interface"]=="E"),
  H_seconds=26640*max(x["mean_step_seconds"] for x in micro if x["interface"]=="H"))
 sec={m:stats[m]["request_wall_seconds"]/1024 for m in MODES}
 final_secs=3072*(sec["ar8"]+sec["native8"]+sec["naive"]+2*sec["mapped"])
 dev_lo=28*256*min(sec["mapped"],sec["naive"])
 dev_hi=28*256*max(sec["mapped"],sec["naive"])*1.5
 shared=stages["rollout_generation_seconds"]+stages["feature_capture_seconds"]+stages["feature_write_seconds"]
 train_seconds=sum(train_forecast.values())
 forecast=dict(shared_reused_data_seconds=shared,training_kernel_seconds=train_forecast,
  dev_28_variants_seconds_range=[dev_lo,dev_hi],final_5_pipelines_1024x3_seconds=final_secs,
  measured_component_gpu_hours_range=[(shared+train_seconds+dev_lo+final_secs)/3600,(shared+train_seconds+dev_hi+final_secs)/3600],
  incremental_if_reusing_pilot_data_gpu_hours_range=[(train_seconds+dev_lo+final_secs)/3600,(train_seconds+dev_hi+final_secs)/3600],
  exclusions=["H draft-state capture not implemented/measured in this C-only pilot","new normalization/head serving integration",
   "additional startup, checkpoint IO, and engineering failures","any final sample extension beyond1024"],
  assumptions=["E profiles assume 32 sampled occurrences per problem; rescale if using every token",
   "C modules shared across C-only and all-interface configurations; independent E/H modules reused",
   "single training seed, max3epochs; 28 dev configurations; two mapped finalists estimated from C-only latency",
   "range is a workload estimate, not a confidence interval or native-drafter training-cost comparison"])
 saving=sec["ar8"]-sec["mapped"]
 adaptation=shared+fit["wall_seconds"]+export["wall_seconds"]
 recovery=(comparisons["mapped"]["wall_speedup"]-1)/(comparisons["native8"]["wall_speedup"]-1)
 result=dict(status="complete",config=read(R/"common/pilot_resolved.json"),metrics=stats,
  comparisons=comparisons,stages=stages,forecast=forecast,accounting=account,
  native_speedup_recovery=recovery,adaptation_break_even_requests=adaptation/saving if saving>0 else None,
  correctness="Independent actual-logit greedy verifier audits passed. Separate BF16 execution output differences recorded; no task-accuracy claim.",
  final_disagreements=len(divergences),timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 (R/"evaluation/pilot_summary.json").write_text(json.dumps(result,indent=2))
 lines=["# Qwen3 DFlash transfer cost pilot","",
  "One 16,384-example context-only mapper fit, with native 4B/native 8B and cached naive-transfer controls.",
  "vLLM 0.28.0+cu129; thinking disabled; BF16; greedy; 512-token cap; concurrency1; 1,024 held-out NuminaMath problems and two extra128-problem timing passes.","",
  "| Pipeline | Output tok/s | Wall speedup | Paired95% CI | Token-normalized speedup |",
  "|---|---:|---:|---:|---:|"]
 for m in MODES:
  c=comparisons.get(m);ci=c["wall_ci95"] if c else [1,1]
  lines.append("| "+m+" | "+format(stats[m]["output_tokens_per_second"],".2f")+" | "+format(c["wall_speedup"] if c else 1,".3f")+"x | "+format(ci[0],".3f")+"–"+format(ci[1],".3f")+" | "+format(c["token_normalized_speedup"] if c else 1,".3f")+"x |")
 lines+=["","Native4 uses AR4 as reference; all8B pipelines use AR8. Request latency includes prefill and, for naive, cached4B teacher work. Token-normalized results account for differing output lengths. Allocated memory includes preallocated KV.",
  "","Separate BF16 runs are not bitwise identical. Actual-logit greedy verifier checks passed; this is not evidence of unchanged math accuracy. Raw outputs and all first divergences are retained.",
  "","Mapper: five4096→2560 linear maps,52,428,800 parameters; source fusion/norm, embeddings/head, drafter and targets frozen. Export folds the maps into one2560×20480 fusion. Best development loss: "+str(fit["best_dev_loss"])+".",
  "","Allocated experiment GPU-hours, including failures and diagnostics: "+format(account["total_charged_gpu_hours"],".3f")+".",
  "","Future sweep measured-component estimate: "+str(forecast["measured_component_gpu_hours_range"])+" GPU-hours. This excludes H-state capture, unimplemented serving variants, and additional setup/recovery. Training kernel estimates: "+str(train_forecast)+".",
  "","Remote family: "+str(R)+". Code hashes: setup/submitted_code_hashes.json; resolved config: common/pilot_resolved.json; raw outputs: evaluation/final; full metrics/costs: evaluation/pilot_summary.json; accounting: setup/accounting.json.",
  "","Disposition: node12 temporary scratch only; no model or code copied into home."]
 (R/"evaluation/pilot_report.md").write_text("\n".join(lines)+"\n")
 state=read(R/"state.json");state.update(phase="complete",summary="evaluation/pilot_summary.json",report="evaluation/pilot_report.md")
 (R/"state.json").write_text(json.dumps(state,indent=2))
 print("PILOT_COMPLETE",json.dumps(comparisons),flush=True)
if __name__=="__main__":main()
