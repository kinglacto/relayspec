"""Combine audited results into a concise scientific record."""
from common import *
import statistics,datetime

def read(p):return json.loads((R/p).read_text())
def main():
    rank=read('results/final.json');fresh=read('results/confirmation.json');extras=read('results/confirmation_compression.json');rep=read('results/repeats.json');body=read('results/body_compression.json');account=read('results/accounting.json');comp=read('results/compression.json')
    adapted=fresh['targets']['adapted'];base=fresh['targets']['base'];native=adapted['original']['seconds'];ar=adapted['ar']['seconds']
    seeds={}
    for k in ['fusion_r56','draft_r3','fusion_svd2_from_r56']:
        first=extras[k] if k=='fusion_svd2_from_r56' else adapted[k]
        rows=[{'seed':42,**first}]+[rep['variants'][f'{seed}_{k}'] for seed in [43,44]]
        assert all(x['exact']==128 for x in rows)
        taus=[x['acceptance']['mean_acceptance_length'] for x in rows];seconds=[x['seconds'] for x in rows];speeds=[native/x for x in seconds]
        seeds[k]={'seeds':[42,43,44],'acceptance_mean':statistics.mean(taus),'acceptance_sd':statistics.stdev(taus),
          'seconds_mean':statistics.mean(seconds),'seconds_sd':statistics.stdev(seconds),'speedup_mean':statistics.mean(speeds),'speedup_range':[min(speeds),max(speeds)],'per_seed':[{'seed':x['seed'],'seconds':x['seconds'],'acceptance':x['acceptance']['mean_acceptance_length'],'speedup':native/x['seconds']} for x in rows]}
    small=extras['fusion_svd2_from_r56'];source=adapted['fusion_r56'];full=extras['full_mapper'];saving=(native-small['seconds'])/128
    generation=read('results/reused_rollout_cost.json');gen=0
    for line in generation['raw_generation_job_accounting'].splitlines():
        a=line.split('|')
        if '.' not in a[0]:gen+=int(a[2])
    source_fit=next(x for x in account['jobs'] if x['stage']=='train_fusion_r56')
    compression=next(x for x in account['jobs'] if x['stage']=='compression_more')
    parent_account=json.loads((PREV/'results/accounting.json').read_text())
    capture=sum(x['gpu_seconds'] for x in parent_account['jobs'] if x['slurm_job_id'] in ['28484','28485','28486','28487']);assert capture==448
    fit_gpu_seconds=source_fit['gpu_count']*source_fit['elapsed_seconds']
    amort={'per_request_gpu_seconds_saved':saving,'historical_generation_gpu_seconds':gen,'parent_dense_capture_gpu_seconds':capture,
      'source_fit_allocated_gpu_seconds':fit_gpu_seconds,'compression_batch_allocated_gpu_seconds':compression['gpu_count']*compression['elapsed_seconds'],
      'note':'Charges all historical generation jobs (including the canceled/resumed phase) and the whole compression job conservatively. Excludes verification/evaluation, model acquisition, storage and production overhead. Assumes the same request distribution and single-GPU request cost.'}
    amort['generation_capture_fit_compression_gpu_seconds']=gen+capture+fit_gpu_seconds+amort['compression_batch_allocated_gpu_seconds'];amort['break_even_requests']=amort['generation_capture_fit_compression_gpu_seconds']/saving
    s=small['speedup_vs_original'];amdahl={str(f):1/(1-f+f/s) for f in [.5,.8,.9,1]}
    summary={'three_seed':seeds,'rank2_seed42':{'trained_parameters':860160,'stored_factor_parameters':30720,'factor_file_bytes':123024,
       'retained_source_latency_reduction':(native-small['seconds'])/(native-source['seconds']),
       'retained_full_mapper_latency_reduction':(native-small['seconds'])/(native-full['seconds']),
       'speedup_vs_ar':ar/small['seconds'],'bootstrap95_vs_original':small['paired_prompt_bootstrap95_vs_original']},
       'amortization':amort,'application_amdahl_speedup_by_llm_fraction':amdahl,'actual_study_gpu_hours':account['actual_gpu_hours']}
    put(R/'results/summary.json',summary)
    lines=['# LoRA drafter rank and compression study — 2026-09-07','',
      'A two-direction fusion update preserves essentially all of the trained rank 56 fusion update’s latency reduction on a fresh 128-prompt GSM8K set. Removing those directions removes the measured gain. The same trained fusion also improves the base target without LoRA, so these results support workload adaptation and do not isolate a LoRA-specific repair mechanism.','',
      '## Setup','',
      '- Target: original Qwen/Qwen3-4B plus witcheer/qwen3-4b-gsm8k-grpo; original z-lab/Qwen3-4B-DFlash-b16 drafter. Pins, prompt and original deployment deviations are retained in the parent study and setup contracts.',
      '- Reused 4,096 GSM8K training examples, 544,585 saved response tokens, 4,096-token response cap; three epochs, 1,536 optimizer updates, effective batch 8, eight DFlash anchors, block 16, unchanged upstream hard-token CE. Final checkpoint for every fit; no dev selection.',
      '- Reused dense adapted-target features (23.84 GB) from the pinned SpecForge commit 953d43a upstream objective study. No new rollout generation or feature collection.',
      '- Fusion update: F(h)=F0 h+B A h, with frozen normalization and all draft blocks/embeddings/head frozen. F0 is 2,560 × 12,800. Drafter LoRA instead changes seven projections in each of five draft blocks; fusion stays frozen. Alpha equals rank, zero dropout.',
      '- Evaluation: native vLLM, L40S, one GPU per request, greedy, thinking disabled, 2,048-token cap. 128 original exploratory prompts and 128 newly reserved, disjoint test prompts. Warm request time includes inference; startup/warmup/counter reads excluded. All reported speculative sequences match their corresponding AR reference exactly.',
      '- Acceptance length is 1 + accepted draft tokens / verification iterations, including the bonus token. Timings compare identical target outputs. Exact agreement does not imply correct math answers.','',
      '## Original 128: fixed-budget rank curve','',
      '| Variant | Trained parameters | Fit wall seconds (2 GPUs) | Acceptance | Speedup vs original draft |',
      '|---|---:|---:|---:|---:|']
    for k,x in rank['variants'].items():lines.append(f"| {k} | {x['trainable_parameters']:,} | {x['training_seconds']:.1f} | {x['acceptance']['mean_acceptance_length']:.3f} | {x['speedup_vs_original']:.3f}x |")
    lines+=['','Controls in this screening table are reused; the fresh comparison below uses newly measured controls. A fixed optimizer recipe is not a claim that each parameterization is individually optimized.','',
      '## Fresh 128: adapted target, seed 42','',
      '| Variant | Acceptance | Request seconds | Speedup vs original draft | Speedup vs AR |',
      '|---|---:|---:|---:|---:|']
    table=[('Original drafter',adapted['original']),('Fusion rank 56',source),('Drafter LoRA rank 3',adapted['draft_r3']),('Fusion compressed rank 2',small),('Fusion compressed rank 1',extras['fusion_svd1_from_r56']),('Fusion with top 2 removed',extras['fusion_tail_after2']),('Full mapper reference',full),('Body LoRA compressed rank 1/projection',body)]
    for name,x in table:lines.append(f"| {name} | {x['acceptance']['mean_acceptance_length']:.3f} | {x['seconds']:.3f} | {native/x['seconds']:.3f}x | {ar/x['seconds']:.3f}x |")
    lines+=['',f"Rank 2 retains {summary['rank2_seed42']['retained_source_latency_reduction']*100:.2f}% of its source fusion’s latency reduction and {summary['rank2_seed42']['retained_full_mapper_latency_reduction']*100:.2f}% of the full mapper reference’s reduction. Its paired-prompt bootstrap 95% interval versus original is [{small['paired_prompt_bootstrap95_vs_original'][0]:.3f},{small['paired_prompt_bootstrap95_vs_original'][1]:.3f}]x; this resamples prompts, not independent hardware runs.",
      '', 'Rank 2 is **post-training compression** of the 860,160-parameter fit, not training 30,720 parameters from scratch. The FP32 factor file is 123,024 bytes. All measured models use static merged checkpoints; this is not a demonstrated reduction in total resident GPU memory or a dynamic multi-adapter serving result. The compressed body control stores 286,720 factor parameters and also retains its source rank 3 training cost.','',
      '## Seed stability on the fresh set','',
      '| Variant | Acceptance mean ± sample SD (3 seeds) | Speedup range |',
      '|---|---:|---:|']
    for k,x in seeds.items():lines.append(f"| {k} | {x['acceptance_mean']:.3f} ± {x['acceptance_sd']:.3f} | {x['speedup_range'][0]:.3f}–{x['speedup_range'][1]:.3f}x |")
    subspaces=read('results/seed_subspaces.json')['comparisons']
    principal=[z for x in subspaces.values() for key in ['left_principal_cosines','right_principal_cosines'] for z in x[key]]
    lines+=['',f"The rank 2 subspaces have left/right principal cosines spanning {min(principal):.3f}–{max(principal):.3f} across seeds. This is a stability diagnostic, not a claim of a unique optimum.",'', 'Seeds 42/43/44 vary initialization and anchor sampling; data order remains fixed. Every repeat matches all 128 AR outputs. Control timing is reused across these repetitions; seed variance is not independent hardware-repeat variance.','',
      '## Controls and interpretation','',
      f"Without target LoRA, the same fusion update increases acceptance from {base['original']['acceptance']['mean_acceptance_length']:.3f} to {base['fusion_r56']['acceptance']['mean_acceptance_length']:.3f}, with {base['fusion_r56']['speedup_vs_original']:.3f}x speedup. Thus a large benefit is shared by the base target. A matched base-target training experiment would be needed for a causal separation of domain versus target adaptation.",
      '', 'FP32 fusion-r56 factors have 99.926% of update energy in their leading two directions. BF16 merged-weight subtraction creates rounding tails, so its apparent numerical rank is not the rank of the learned FP32 update. Rank 1 and top-two-removal controls are explicitly exploratory secondary interventions; the smallest rank 56/drafter-r3 pair and fresh subset were fixed before rank results.',
      '', 'The following compression table uses the original 128 exploratory prompts and reused controls.', '', '| Compression source | Kept rank | Weight energy retained | Acceptance | Speedup |','|---|---:|---:|---:|---:|']
    for k,x in comp['variants'].items():
        c=x['compression'];lines.append(f"| {k} | {c['rank']} | {c['retained_update_energy']*100:.3f}% | {x['acceptance']['mean_acceptance_length']:.3f} | {x['speedup_vs_original']:.3f}x |")
    wall=read('results/concurrency.json')['gpu_job_span_seconds']
    checked=read('results/global_token_audit.json');assert checked['all_exact']
    rounded=sum(__import__('math').ceil(x['elapsed_seconds']/60)*x['gpu_count']/60 for x in account['jobs'])
    cleanup=read('results/artifact_manifest.json').get('deleted_check_weight_bytes',0)
    lines+=['', 'The full-mapper compression retains more weight energy than direct-full-fusion compression but loses much more acceptance. Weight energy is therefore insufficient to choose a compression rank across these parameterizations.','',
      '## Cost and practical scope','',
      f"This entire new study used {account['actual_gpu_hours']:.3f} actual GPU-job hours, including validation/failures, training, fresh controls, compression and repetitions. See results/accounting.json and concurrency.json for individual jobs and the independent four-GPU cap audit. GPU-job span was {int(wall//60)}m{int(wall%60):02d}s, including gaps between stages. The conservative minute-rounded ledger charges {rounded:.3f} GPU-hours.",'',
      f"For a single rank 2 adapter, conservative historical generation + dense capture + source fit + compression allocation totals {amort['generation_capture_fit_compression_gpu_seconds']:.0f} GPU-seconds. The fresh measured saving is {saving:.4f} GPU-seconds per comparable request, implying about {amort['break_even_requests']:,.0f} requests to amortize those components. This excludes validation/evaluation and deployment/storage costs and does not claim a production break-even volume.",'',
      f"Amdahl’s law: if these LLM calls represent 80% of application latency, the measured {small['speedup_vs_original']:.3f}x LLM gain gives {amdahl['0.8']:.3f}x application speedup; at 50%, it gives {amdahl['0.5']:.3f}x. Saturated throughput and unmerged multi-adapter overhead have not been measured.",
      '', '## Paper positioning','',
      'Very low useful ranks and seed-subspace analyses are already studied in the [LoRA paper](https://arxiv.org/html/2106.09685v2#S7.SS2). Domain-specific DFlash LoRA serving is already proposed in a [vLLM RFC](https://github.com/vllm-project/vllm/issues/52038); its private-data claims were not independently replicated here. The potentially useful distinction is conditioning-interface sufficiency with functional deletion controls, not low rank or drafter LoRA alone.',
      '', 'These results do not yet establish an A* paper claim. The next decisive studies are additional distinct workloads/target adapters, a stronger target-versus-domain control, and measured deployment economics for a shared frozen drafter. Training rank 2 directly, compressed-body hyperparameter optimization and a general theory of feature transport remain untested.',
      '', '## Artifacts','',
      f"The independent final audit verified {checked['prompt_comparisons']:,} prompt comparisons across {checked['pipelines']} pipelines ({checked['output_tokens_compared']:,} output tokens), with zero token or finish-reason disagreements. Disposable check-export weights totaling {cleanup/1e9:.2f} GB were removed after hashing; final research artifacts remain intact.",'', 'Scientific outputs are under experiments/dflash_lora_rank_20260907/results/: final.json, confirmation.json, confirmation_compression.json, repeats.json, compression.json, body_compression.json, summary.json, accounting.json and seed_subspaces.json. Source/recipe/data provenance and numerical release audits remain machine-readable in setup/ and validation/. Original rollouts, dense features and all final checkpoints are preserved. No standalone preflight experiment log was created.','']
    log=BASE/'experiment_logs/2026-09-07_dflash_lora_rank.md';log.write_text('\n'.join(lines))
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
