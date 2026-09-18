# Transformers standalone architecture ablation

All24 evaluations are complete: AR/native controls and six existing AUF checkpoints for each of GSM8K,KiCad,NanoCoder. Each configuration covers the same128 held-out domain prompts. No new training was performed for this table.

## Models and execution

The target is always Qwen3-4B with the corresponding task LoRA applied and merged using PEFT `merge_and_unload()`. The native DFlash draft is the common initialization for all variants. Adapter locations and exact checkpoint provenance/hashes are recorded in `experiments/dflash_transformers_20260912/assets/manifest.json`; per-shard records retain the active target adapter path and DFlash package provenance.

Use pinned DFlash0.1.0 upstream `dflash_generate`, Torch2.13.0+cu129,Transformers5.16.1,PEFT0.20.0,BF16 and default SDPA on eight L40S GPUs across nodes08/09. Each GPU executes one request at a time; there is no tensor parallel inference. AR uses the same upstream generator's block-size1 path; native/adapted DFlash uses block size16. Temperature0,top-p1,top-k0,thinking disabled. Response caps are2048 for GSM8K/NanoCoder and8192 for KiCad. Preserve the stored chat messages; apply the target tokenizer's nonthinking chat template. NanoCoder uses its adapter tokenizer, the other domains use the base tokenizer. Stops come from upstream `stop_token_ids`.

Eight prompt shards/domain,16 requests/shard. Load target and draft once per worker; reset native draft tensors before overlaying each architecture's exported BF16 weights. Each method gets two64-token warmup requests from training prompts. CUDA synchronization brackets each timed `dflash_generate` call. Tokenization,model loading,warmup and JSON writes are outside request timing; per-request target prefill and generation are inside it. Raw records include generated IDs,text,request seconds,TTFT,upstream TPOT and acceptance-step lengths.

Output agreement and output-length validity were not checked, as requested. Results are observed generation performance, without a claim of bitwise-identical outputs. Generated token counts are used only to compute rates here.

## Existing training recipe and architectures

All18 checkpoints use4096 cached training examples/domain,4096 maximum response tokens,32 sampled anchors/example (bounded by valid positions),one epoch,512 optimizer updates,global batch8,two GPUs,per-GPU batch2 and gradient accumulation2. Seed42,AdamW1e-4,zero weight decay,gradient clip1,5% warmup then cosine schedule. Exact original per-checkpoint fit times and source hashes are preserved in the asset manifest. No target decoding or feature extraction occurs in this reevaluation.

Let h concatenate five2560-dimensional context vectors and partition frozen fusion F=[F1,…,F5]. Five-W learns W_i∈R^(2560×2560), initialized to identity, giving sum_i F_i W_i h_i. Five-BA replaces each W_i with B_i A_i; the original cached PCA initialization and ranks28/56/128 are retained. These are pure low-rank replacements, not identity-plus-low-rank residuals. Full fusion residual learns a zero-initialized ΔF, giving(F+ΔF)h. Body LoRA trains rank128,alpha256 adapters on all attention and MLP projections in the five draft blocks; fusion stays frozen. All updates are folded into exported weights before evaluation, so five-W/BA/residual variants use the normal fusion layer at inference.

The original AUF objective is token CE through the first greedy failure inclusive. For supervised position j, define c_j=1[argmax q_j=y_j], validity m_j, and detached strict-prefix support s_j=prod_(k<j)(c_k OR NOT m_k). The loss is sum_j m_j s_j[-log q_j(y_j)] / sum_j m_j s_j, aggregated through the existing training wrapper. Slots after the first failure have zero support. This is our modified objective, not the upstream decaying CE objective.

## Metrics and complete results

Primary rate is the arithmetic mean across prompts: meanTPS=(1/128)sum_i(N_i/t_i). Speedup%=100(meanTPS_method/meanTPS_baseline−1). Each prompt has equal weight. Aggregate N/sum(t) is retained only as a secondary CSV field. Acceptance length is the mean produced-token count per upstream verification step,including bonus tokens,excluding the initial prefill token. Original training times are shown separately from this evaluation-only run.

| Domain | Method | Prompts | Tokens/s | vs AR (%) | vs native (%) | Acceptance length | Trainable params | Original fit (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| math | ar | 128 | 38.81 | +0.0% | -69.5% | — | 0 | 0.0 |
| math | native | 128 | 127.13 | +227.6% | +0.0% | 4.472 | 0 | 0.0 |
| math | maps_full | 128 | 174.90 | +350.6% | +37.6% | 5.992 | 32,768,000 | 159.8 |
| math | fusion_delta | 128 | 168.27 | +333.5% | +32.4% | 5.809 | 32,768,000 | 156.3 |
| math | body_r128 | 128 | 173.42 | +346.8% | +36.4% | 5.937 | 36,700,160 | 163.5 |
| math | maps_r28 | 128 | 72.39 | +86.5% | -43.1% | 2.382 | 716,800 | 151.1 |
| math | maps_r56 | 128 | 99.26 | +155.7% | -21.9% | 3.213 | 1,433,600 | 152.6 |
| math | maps_r128 | 128 | 131.24 | +238.2% | +3.2% | 4.339 | 3,276,800 | 148.0 |
| kicad | ar | 128 | 38.42 | +0.0% | -76.5% | — | 0 | 0.0 |
| kicad | native | 128 | 163.34 | +325.1% | +0.0% | 5.991 | 0 | 0.0 |
| kicad | maps_full | 128 | 309.56 | +705.7% | +89.5% | 11.259 | 32,768,000 | 319.3 |
| kicad | fusion_delta | 128 | 235.96 | +514.2% | +44.5% | 8.777 | 32,768,000 | 304.7 |
| kicad | body_r128 | 128 | 286.59 | +645.9% | +75.5% | 10.495 | 36,700,160 | 310.0 |
| kicad | maps_r28 | 128 | 184.28 | +379.6% | +12.8% | 6.618 | 716,800 | 310.6 |
| kicad | maps_r56 | 128 | 220.72 | +474.5% | +35.1% | 8.119 | 1,433,600 | 299.2 |
| kicad | maps_r128 | 128 | 258.69 | +573.3% | +58.4% | 9.456 | 3,276,800 | 289.2 |
| nanocoder | ar | 128 | 39.01 | +0.0% | -74.0% | — | 0 | 0.0 |
| nanocoder | native | 128 | 150.21 | +285.1% | +0.0% | 5.111 | 0 | 0.0 |
| nanocoder | maps_full | 128 | 162.32 | +316.1% | +8.1% | 5.549 | 32,768,000 | 165.4 |
| nanocoder | fusion_delta | 128 | 162.45 | +316.5% | +8.2% | 5.542 | 32,768,000 | 165.3 |
| nanocoder | body_r128 | 128 | 164.96 | +322.9% | +9.8% | 5.593 | 36,700,160 | 168.8 |
| nanocoder | maps_r28 | 128 | 56.40 | +44.6% | -62.5% | 1.833 | 716,800 | 156.9 |
| nanocoder | maps_r56 | 128 | 76.12 | +95.1% | -49.3% | 2.400 | 1,433,600 | 152.6 |
| nanocoder | maps_r128 | 128 | 106.96 | +174.2% | -28.8% | 3.387 | 3,276,800 | 155.1 |

Acceptance length is the upstream mean number of produced tokens per verification step, including the bonus token. The first prefill token is excluded. Fit times belong to the original checkpoint training and are not costs of this evaluation rerun.

Reproduce evaluation with `launch_rerun.py`, collect with `collect_rerun.py`, aggregate with `report_rerun.py`. All48 shard jobs completed successfully; job IDs and statuses are in `setup/rerun_jobs.json` and `setup/rerun_status.json`.
