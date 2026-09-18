from common import *
import subprocess
subprocess.run([sys.executable,str(R/'collect.py')],check=True)
s=json.loads((R/'results/summary.json').read_text())
lines=['# KiCad AUF: expanded unique training data','',
'Target: Qwen3-4B with the pinned KiCad LoRA active. Reuse the canonical KiCad prompt/split contract and 4096-response-token cap. The eligible deduplicated training pool contains 15,366 prompts: 4,096 cached plus 11,270 newly generated. Evaluation uses the same 128 held-out prompts and 8192 response-token cap as the preceding study. Thinking disabled; greedy vLLM on L40S.','',
'Only fusion-r56 is fitted: F = F0 + BA, A in R^(56 x 12800), B in R^(2560 x 56), alpha/r=1; 860,160 trainable parameters. Initialize native drafter plus random A/zero B; freeze target, drafter body, normalization, embeddings and head. Fold BA into the fusion matrix for inference.','',
'Dense BF16 features are captured from target layers with vLLM boundaries [2,10,18,26,34]; training samples eight DFlash blocks per example, each a clean anchor plus 15 prediction slots. This is sampled-anchor AUF, not the dense NanoCoder recipe. L = sum(m*w*CE)/sum(m*w), where w_j is the detached product of correctness indicators at eligible positions before j. Include the first failure; ignore padding/anchor and positions after failure. The AUF formula adaptation and runtime inherit the validated preceding study, not an official full-paper replication.','',
'One pass through all 15,366 unique examples, shuffled shards/length buckets with seed42; the six-example tail stays last. Two-GPU DDP, microbatch2, two accumulation steps, global batch8 (final batch6 split3 per rank). Weight the last microbatches by their example fractions; ordinary full batches retain the prior mean-of-microbatches normalization. AdamW LR1e-4, betas .9/.999, eps1e-8, weight decay0, clipping1, 5% warmup/cosine over 1921 updates, FP32 factors/BF16 forwards. Save4000/8000/12000/15366; evaluate only8000 and15366. The8k checkpoint shares this full-run schedule; no checkpoint selection.','',
'Native/uniform/priorAUF controls reuse matching earlier L40S measurements. Ratios use summed request times, including prefill/decode and excluding load/warmup. Bootstrap intervals reflect prompt variability only. All new and reused rows are checked against the active target AR token IDs and finish reasons.','',
'| Checkpoint | Tokens/s | x native | x uniform | Mean acceptance length | Fit seconds |', '|---|---:|---:|---:|---:|---:|']
for n in [8000,15366]:
 v=s['metrics']['kicad/auf_'+str(n)]
 lines.append(f"| {n} | {v['tokens_per_second']:.2f} | {v['speedup_vs_native']:.4f} | {v['speedup_vs_uniform']:.4f} | {v['tau']:.4f} | {v['training']['training_seconds']:.1f} |")
lines+=['','Acceptance length = 1 + accepted draft tokens / verifier iterations. Full counters, acceptance fraction, confidence intervals, and fitting GPU-hours are in results/summary.json; survival in results/acceptance_survival.csv. Exact agreement in results/agreement.json. Source pins, capture checks and immutable job recipes reside in setup/ and validation/. This run changes data coverage and schedule from the prior repeated-4096 duration study; it is not a matched compute scaling law.']
put(R/'results/COMPLETE.json',{'complete':True,'evaluated':[8000,15366],'exact_new_requests':256})
(R/'results/report.md').write_text('\n'.join(lines)+'\n')

log=BASE/"experiment_logs/2026-09-10_dflash_kicad_auf_data_scale.md"
log.parent.mkdir(parents=True,exist_ok=True)
log.write_text((R/"results/report.md").read_text())
