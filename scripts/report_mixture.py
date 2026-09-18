"""Current validated mixture and learned-target-router results."""
from pathlib import Path
import datetime,json
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'experiments/dflash_peak_deployment_20260912'
PORT=ROOT/'experiments/dflash_portable_deployment_20260913'
rows=json.loads((PORT/'results/comparison.json').read_text())
rows=[x for x in rows if x['size']=='qwen4b' and x['device']=='NVIDIA L40S']
index={(x['policy'],x['concurrency'],x['capacity'],x['method']):x for x in rows}
assert len(index)==len(rows)
router=json.loads((P/'results/router.json').read_text())
fits={x['domain']:x for x in json.loads((ROOT/'experiments/dflash_transformers_20260912/results/rerun_table.json').read_text()) if x['method']=='maps_full'}
fit_label=' / '.join(f"{fits[d]['original_fit_seconds']/60:.2f}" for d in ['math','kicad','nanocoder'])
def value(x,key,fmt='.2f'):
 return format(x[key],fmt) if x and x.get(key) is not None else 'Pending'
def gain(x):return value(x,'gain_pct_vs_native')+'%' if x and x.get('gain_pct_vs_native') is not None else 'Pending'
def ar(x):return f"{1+x['gain_pct_vs_ar']/100:.3f}×" if x and x.get('gain_pct_vs_ar') is not None else 'Pending'
text=f'''# Multi-LoRA mixture and learned target-router deployment

Updated {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M UTC}. **Current optimized-vLLM Qwen3-4B results on one L40S per benchmark.** Pending means no completed validated measurement is available; it does not imply that the job is running.

The workload is the same 384 requests: 128 each from GSM8K, KiCad and NanoCoder, with fixed order and response caps. Every request uses its target LoRA. The mapper is the selected **five full W, AUF, 4096 training examples/domain, 32 anchors, one epoch**; the three fitted banks are reused. No body-LoRA comparator or MoE drafter is used here.

**Explicit mixture:** the request supplies its adapter ID. **Learned target router (“MoE”):** a frozen prompt classifier selects a target LoRA and its matching frozen mapper bank. This is request-level routing, not token-level mixing of target weights. Both use one shared target backbone and one shared native DFlash backbone.

## Explicit-ID mixture: client-count ablation

Engine capacity is fixed at 32 sequences while concurrent clients vary. TPS below is **mean per-request tokens/s**, not aggregate server throughput. Under concurrency, requests share the GPU: per-request TPS can fall while total server TPS rises. For example, the completed12-client learned-router mapper run serves about3196 aggregate tokens/s while averaging about202 tokens/s per request. The fit-time column is inherited per-domain cost in GSM8K / KiCad / NanoCoder order; no mapper retraining occurred for different client counts.

| Clients | AR TPS | Native DFlash TPS | Five-W TPS | EAGLE-3 TPS | Five-W gain vs native | Five-W × AR | Five-W acceptance | Mapper fit min (G / K / N) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
'''
for c in [1,4,8,16,32]:
 a,n,m,e=[index.get(('oracle',c,32,k)) for k in ['ar','native','mapped','eagle3']]
 text+=f"| {c} | {value(a,'mean_request_tps')} | {value(n,'mean_request_tps')} | {value(m,'mean_request_tps')} | {value(e,'mean_request_tps')} | {gain(m)} | {ar(m)} | {value(m,'acceptance')} | {fit_label} |\n"
text+='''
## Twelve-client reference: explicit mixture versus learned routing

These runs use capacity 12 and are separate from the fixed-capacity 32 ablation above. All methods within a routing policy receive the same selected targets. AR and native require no mapper fitting; the router is trained once and reused by all learned-routing methods.

| Routing | Method | Mean TPS | Gain vs native | × AR | Acceptance | Mapper fit min (G / K / N) | Router fit CPU s |
|---|---|---:|---:|---:|---:|---|---:|
'''
for policy,label in [('oracle','Explicit ID'),('learned','Learned router')]:
 for method,title in [('ar','AR'),('native','Native DFlash'),('mapped','Five-W AUF'),('eagle3','EAGLE-3')]:
  x=index.get((policy,12,12,method))
  text+=f"| {label} | {title} | {value(x,'mean_request_tps')} | {gain(x)} | {ar(x)} | {value(x,'acceptance') if method!='ar' else '—'} | {fit_label if method=='mapped' else '0 / 0 / 0'} | {router['training_seconds_cpu'] if policy=='learned' else 0:.3f} |\n"
text+=f'''
**Router held-out accuracy: {router['accuracy']*100:.2f}% ({round(router['accuracy']*router['evaluation_examples'])}/{router['evaluation_examples']}).** It trained on {router['training_examples']:,} prompt-only labeled examples in {router['training_seconds_cpu']:.3f} CPU seconds, with {router['parameters']:,} parameters. Confusion matrix (rows=true, columns=selected, order GSM8K/KiCad/NanoCoder): `{router['confusion_matrix']}`. This is domain-routing accuracy, not answer accuracy.

## Inherited mapper fitting costs

| Domain | Examples | Anchors | Epochs | Trainable parameters | Fit seconds | Fit minutes | GPU-hours |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for d,title in [('math','GSM8K'),('kicad','KiCad'),('nanocoder','NanoCoder')]:
 x=fits[d];text+=f"| {title} | 4096 | 32 | 1 | {x['trainable_parameters']:,} | {x['original_fit_seconds']:.2f} | {x['original_fit_seconds']/60:.2f} | {x['original_fit_gpu_hours']:.4f} |\n"
text+='''
These are optimizer fitting costs, excluding earlier rollout generation and feature extraction. Each fitted map is folded into its fusion matrix before serving; the runtime selects the matching fusion bank for each request/token group.

## Operational metrics for completed runs

Aggregate TPS includes workload drain; request latency excludes waiting for the client semaphore. TTFT and TPOT are measured through loopback streaming HTTP. GPU memory is the allocator's reserved memory at the final snapshot, not an independently measured peak. Fitting times are the inherited costs above and do not change between these rows.

| Routing | Clients / capacity | Method | Aggregate TPS | Mean latency s | TTFT s | TPOT ms | Acceptance | Reserved GiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
'''
for x in sorted(rows,key=lambda x:(x['policy'],x['concurrency'],x['capacity'],x['method'])):
 text+=f"| {x['policy']} | {x['concurrency']} / {x['capacity']} | {x['method']} | {x['aggregate_serving_tps']:.2f} | {x['mean_latency_seconds']:.3f} | {x['mean_ttft_seconds']:.3f} | {x['mean_tpot_seconds']*1000:.3f} | {value(x,'acceptance') if x['method']!='ar' else '—'} | {x['reserved_bytes']/2**30:.2f} |\n"
text+=r'''
## Measurement contract and interpretation

For request i, let Tᵢ be generated tokens and tᵢ its measured latency. Primary mean TPS is (1/N)ΣᵢTᵢ/tᵢ; percentage gain is 100(meanTPS_method/meanTPS_native−1). Aggregate serving TPS isΣᵢTᵢ divided by elapsed workload time. These measure different aspects of serving and must not be interchanged. Acceptance is 1 + accepted draft tokens/verification rounds from timed counter deltas, including the bonus token.

The backend uses optimized vLLM compilation mode 3, CUDA graphs, supported asynchronous scheduling, BF16, and disabled batch-invariant execution. Prefix caches are reset before timing. Only complete measurements with zero JIT events during the timed interval enter these tables. Baselines are paired by device type, target size, client count, engine capacity, routing policy and ordered request/target IDs.

EAGLE-3 uses vLLM's three speculative tokens; DFlash uses fifteen. This is a disclosed backend configuration difference, not a proposal-budget-matched algorithm comparison. EAGLE's Transformers standalone tree configuration is different again. Token-agreement and output-length validity checks were waived; these tables do not establish bitwise equality. These are tested optimized settings, not proof of a global performance maximum.

The five-W mapper retains roughly 41–47% higher mean request TPS than native DFlash across the completed client-count settings. Learned routing retains a similar benefit at 12 clients. This is a measured deployment result for these workloads, checkpoints and hardware; broad production generalization and repeat-run variability remain separate questions.

## Additional hardware and target-size work

Qwen3-8B math/CodeAlpaca mixture and learned-router serving are in progress; completed measurements appear below as they become available. The frozen 8B router has 255/256 correct held-out routes (99.61%) and took 3.23 CPU seconds to fit. A100 and DGX Spark evaluations are deferred by the user and excluded from the current run scope.

Sources: `experiments/dflash_portable_deployment_20260913/results/comparison.json`, `experiments/dflash_peak_deployment_20260912/measurements/`, and its `results/router.json`. Exact source filenames and metrics are retained in the comparison JSON. Regenerate this report with `python3 experiments/dflash_portable_deployment_20260913/report.py` followed by `python3 scripts/report_mixture.py` after collecting results.
'''
eight=[x for x in json.loads((PORT/'results/comparison.json').read_text()) if x['size']=='qwen8b' and x['device']=='NVIDIA L40S']
if eight:
 text+='\n## Qwen3-8B completed serving measurements\n\nTwo-domain workload:128 math and128 CodeAlpaca requests. Other cells remain pending. Fitting costs are4.06 /4.02minutes for math/code respectively, excluding generation and extraction.\n\n| Routing | Clients | Method | Mean TPS | Aggregate TPS | Gain vs native | × AR | Acceptance | Fit min (math / code) |\n|---|---:|---|---:|---:|---:|---:|---:|---|\n'
 for x in sorted(eight,key=lambda x:(x['policy'],x['concurrency'],x['method'])):
  text+=f"| {x['policy']} | {x['concurrency']} | {x['method']} | {value(x,'mean_request_tps')} | {value(x,'aggregate_serving_tps')} | {gain(x)} | {ar(x)} | {value(x,'acceptance')} | {'4.06 / 4.02' if x['method']=='mapped' else '0 / 0'} |\n"
(ROOT/'mixture.md').write_text(text)
print('Wrote mixture.md:',len(rows),'completed serving rows')
