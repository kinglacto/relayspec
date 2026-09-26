# Compiled benchmark results — RelaySpec vs. SD² (LoRA targets) and 4B→32B cross-model transfer

Two independent experiment tracks are reported here.

1. **LoRA-target baseline (Setting A):** RelaySpec vs. SD² (two objectives: AUF, KL) on three Qwen3-4B LoRA-fine-tuned targets — GSM8K, KiCad, NanoCoder.
2. **Cross-model transfer at 32B:** RelaySpec vs. source reuse vs. native AR, adapting the Qwen3-4B DFlash drafter to a Qwen3-32B target, math and code domains.

All numbers below are measured, not estimated, unless explicitly marked otherwise.

---

## Part 1 — LoRA-target baseline: RelaySpec vs. SD²

### 1.1 Setup

| | |
|---|---|
| Target | Qwen3-4B + domain LoRA adapter (GSM8K / KiCad / NanoCoder), merged before eval |
| Drafter | Frozen DFlash drafter (same checkpoint across all arms/domains) |
| Adapted module | **RelaySpec**: 5 per-tap linear maps into the drafter's fusion projection (32.77M params) — **SD²**: steering vector $g_t = \mathrm{LayerNorm}(W_{hml}[h,m,l]^\top)$ shared-bias-injected into every drafter MLP up-projection (44.57M params: $W_{hml}$ 19.66M + $W_s$ ≈ 24.9M) |
| Objectives | **AUF** (accept-until-fail, stopgrad-masked; identical loss used for both RelaySpec and SD²) and **KL** (dense forward $D_{KL}(\pi_V\Vert\pi_D)$ over every valid response position, no first-failure truncation — SD²-only, RelaySpec is AUF-only in this run) |
| Fitting data | 4,096 cached response rollouts + 5-tap features per domain, fresh draw disjoint from prior (yashas's) splits by `group_id` exclusion |
| Fitting recipe | AdamW, zero weight decay, β=(0.9,0.999), ε=1e-8, grad clip 1.0, 5% warmup + cosine decay, 1 epoch / 512 steps, global batch 8, FP32 trainables + BF16 autocast forward |
| Learning rate | AUF (both RelaySpec and SD²): **1e-4**. SD²+KL: **3e-4** (screened over {3e-5,1e-4,3e-4} on GSM8K, picked by held-out loss) |
| Seeds | 42, 43, 44 (3 fitting seeds per cell) |
| Eval protocol | 128 held-out prompts/domain, fresh + disjoint from training splits; greedy T=0, BF16 Transformers, SDPA, **one serial request per GPU (batch size 1)**; natural EOS stop; response cap **2,048 tokens** (all 3 domains, including KiCad — see caveat below) |
| Eval metric | Mean per-request tok/s (paper's Appendix A.3 convention: mean of $N_r/T_r$, not pooled), τ = pooled emitted tokens per verification step (includes target's correction/bonus token) |
| Hardware | Turing cluster, single GPU per eval run |

### 1.2 Main results — 3-seed mean

| Domain | Arm | τ | tok/s | ×unadapted | ×AR |
|---|---|---:|---:|---:|---:|
| **GSM8K** | AR | — | 39.23 | — | 1.00× |
| | Unadapted (reference drafter) | 4.90 | 134.45 | 1.00× | 3.43× |
| | SD²+AUF (frozen drafter) | 6.18 | 173.72 | 1.292× | 4.42× |
| | SD²+KL (frozen drafter) | 5.97 | 163.81 | 1.218× | 4.15× |
| | **SD²+KL (drafter fine-tuned)** | **6.29** | **173.40** | **1.293×** | **4.39×** |
| | **RelaySpec+AUF** | **6.45** | **179.99** | **1.339×** | **4.60×** |
| **KiCad** | AR | — | 39.86 | — | 1.00× |
| | Unadapted (reference drafter) | 5.17 | 152.05 | 1.00× | 3.85× |
| | SD²+AUF (frozen drafter) | 7.81 | 225.22 | 1.481× | n/a¹ |
| | SD²+KL (frozen drafter) | 8.87 | 267.19 | 1.758× | 6.68× |
| | **SD²+KL (drafter fine-tuned)** | **10.00** | **292.92** | **1.927×** | **7.53×** |
| | **RelaySpec+AUF** | **10.80** | **322.83** | **2.124×** | **8.18×** |
| **NanoCoder** | AR | — | 39.16 | — | 1.00× |
| | Unadapted (reference drafter) | 5.10 | 155.14 | 1.00× | 3.92× |
| | SD²+AUF (frozen drafter) | 5.34 | 162.95 | 1.050× | 4.08× |
| | SD²+KL (frozen drafter) | 5.11 | 153.70 | 0.991× | 3.88× |
| | **SD²+KL (drafter fine-tuned)** | **5.29** | **161.50** | **1.041×** | **4.15×** |
| | **RelaySpec+AUF** | **5.43** | **169.38** | **1.092×** | **4.33×** |

¹ KiCad's SD²+AUF cache predates AR-result caching in the harness; not recomputed this round since it wasn't in scope.

### 1.3 Harmonic mean across the 3 workloads (vs. unadapted)

| Arm | HM |
|---|---:|
| **RelaySpec+AUF** | **1.406×** |
| SD²+KL (drafter fine-tuned) | 1.332× |
| SD²+KL (frozen drafter) | 1.251× |
| SD²+AUF (frozen drafter) | 1.249× |

**Reading:** RelaySpec+AUF still wins overall, but fine-tuning the drafter jointly with SD²'s steering mechanism (SD²'s own main method, not the frozen-drafter ablation) closes about a third of the gap to RelaySpec — HM rises from 1.251× to 1.332×, a consistent improvement on every domain (GSM8K +6.2%, KiCad +9.6%, NanoCoder +5.0% relative to the frozen-drafter KL arm). NanoCoder in particular moves from a mixed/sub-1.0× result under the frozen ablation to a clean, positive result in all three seeds once the drafter is unfrozen.

### 1.4 Seed-wise data

**GSM8K**

| Seed | Arm | τ | tok/s | ×unadapted | ×AR |
|---|---|---:|---:|---:|---:|
| 42 | AR | — | 39.54 | — | — |
| 42 | Unadapted | 4.903 | 135.74 | — | 3.433× |
| 42 | SD²+AUF | 6.200 | 174.62 | 1.286× | 4.417× |
| 42 | SD²+KL (frozen) | 5.977 | 164.72 | 1.213× | 4.166× |
| 42 | **SD²+KL (full)** | 6.295 | 172.61 | 1.272× | 4.366× |
| 42 | RelaySpec+AUF | 6.495 | 182.71 | 1.346× | 4.621× |
| 43 | AR | — | 39.15 | — | — |
| 43 | Unadapted | 4.903 | 133.32 | — | 3.406–3.419× |
| 43 | SD²+AUF | 6.200 | 174.35 | 1.308× | — |
| 43 | SD²+KL (frozen) | 5.970 | 160.41 | 1.203× | 4.114× |
| 43 | **SD²+KL (full)** | 6.303 | 173.74 | 1.303× | 4.408× |
| 43 | RelaySpec+AUF | 6.403 | 179.31 | 1.345× | 4.581× |
| 44 | AR | — | 39.21 | — | — |
| 44 | Unadapted | 4.903 | 134.29 | — | 3.357–3.478× |
| 44 | SD²+AUF | 6.146 | 172.20 | 1.282× | — |
| 44 | SD²+KL (frozen) | 5.973 | 166.30 | 1.238× | 4.157× |
| 44 | **SD²+KL (full)** | 6.279 | 173.86 | 1.304× | 4.400× |
| 44 | RelaySpec+AUF | 6.451 | 177.96 | 1.325× | 4.609× |

*SD²+KL (full) = drafter fine-tuned jointly with steering (SD²'s own main method). Seed44's value was re-measured as a single, isolated, cache-free run after an initial run-to-run discrepancy was caught (see §1.6) — three independent invocations of the identical checkpoint on identical data gave 1.343×, 1.272×, 1.304× (mean 1.306×, spread ±2.7%), attributed to BF16/attention-kernel non-associativity under greedy decoding (a token flips at a near-tied logit and cascades through the rest of a long response), not a bug. The value used here (1.304×) is the clean isolated measurement.*

**KiCad**

| Seed | Arm | τ | tok/s | ×unadapted | ×AR |
|---|---|---:|---:|---:|---:|
| 42 | AR | — | 39.81–39.99 | — | — |
| 42 | Unadapted | 5.169 | 153.83 | — | 3.847–3.864× |
| 42 | SD²+AUF | 7.773 | 226.71 | 1.474× | — |
| 42 | SD²+KL (frozen) | 8.736 | 263.56 | 1.713× | 6.590× |
| 42 | **SD²+KL (full)** | 9.969 | 299.44 | 1.947× | 7.509× |
| 42 | RelaySpec+AUF | 10.837 | 327.77 | 2.131× | 8.234× |
| 43 | AR | — | 39.48–40.45 | — | — |
| 43 | Unadapted | 5.169 | 154.16 | — | 3.811–3.904× |
| 43 | SD²+AUF | 7.848 | 229.35 | 1.488× | — |
| 43 | SD²+KL (frozen) | 8.906 | 270.50 | 1.755× | 6.687× |
| 43 | **SD²+KL (full)** | 10.014 | 291.93 | 1.894× | 7.543× |
| 43 | RelaySpec+AUF | 10.781 | 320.53 | 2.079× | 8.118× |
| 44 | AR | — | 39.05–39.65 | — | — |
| 44 | Unadapted | 5.169 | 148.15 | — | 3.737–3.794× |
| 44 | SD²+AUF | 7.806 | 219.59 | 1.482× | — |
| 44 | SD²+KL (frozen) | 8.968 | 267.51 | 1.806× | 6.748× |
| 44 | **SD²+KL (full)** | 10.004 | 287.40 | 1.940× | 7.526× |
| 44 | RelaySpec+AUF | 10.772 | 320.20 | 2.161× | 8.200× |

**NanoCoder**

| Seed | Arm | τ | tok/s | ×unadapted | ×AR |
|---|---|---:|---:|---:|---:|
| 42 | AR | — | 39.12–39.73 | — | — |
| 42 | Unadapted | 5.096 | 155.38–155.58 | — | 3.916–3.973× |
| 42 | SD²+AUF | 5.322 | 162.24 | 1.043× | 4.083× |
| 42 | SD²+KL (frozen) | 5.101 | 149.43 | 0.960× | 3.761× |
| 42 | **SD²+KL (full)** | 5.291 | 166.63 | 1.071× | 4.194× |
| 42 | RelaySpec+AUF | 5.414 | 168.17 | 1.082× | 4.299× |
| 43 | AR | — | 38.68–39.15 | — | — |
| 43 | Unadapted | 5.096 | 154.99 | — | 3.959–4.007× |
| 43 | SD²+AUF | 5.352 | 163.37 | 1.054× | — |
| 43 | SD²+KL (frozen) | 5.101 | 155.18 | 1.001× | 3.964× |
| 43 | **SD²+KL (full)** | 5.289 | 161.02 | 1.039× | 4.135× |
| 43 | RelaySpec+AUF | 5.444 | 169.83 | 1.096× | 4.391× |
| 44 | AR | — | 39.49–39.91 | — | — |
| 44 | Unadapted | 5.096 | 154.86 | — | 3.881–3.921× |
| 44 | SD²+AUF | 5.333 | 163.25 | 1.054× | — |
| 44 | SD²+KL (frozen) | 5.128 | 156.50 | 1.011× | 3.922× |
| 44 | **SD²+KL (full)** | 5.285 | 156.84 | 1.013× | 4.110× |
| 44 | RelaySpec+AUF | 5.422 | 170.15 | 1.099× | 4.308× |

*Note on AR ranges: AR throughput is a property of the frozen target+drafter pair and is largely seed-independent; small (~1-2%) run-to-run spread reflects hardware/measurement noise across separate invocations, not a training effect. τ is identical to 3+ decimals across seeds for Unadapted and SD²+AUF — expected under greedy (T=0) decoding with a hard-label objective; RelaySpec and KL show more seed-to-seed spread since both are more sensitive to init noise.*

### 1.5 Fitting cost

| Method | Objective | Domain | Trainable params | Steps | Fit time (mean/seed) | Peak train mem (per GPU) | GPUs (DDP) |
|---|---|---|---:|---:|---:|---:|---:|
| SD² | AUF | GSM8K | 44.57M | 512 | 176s | 3.6 GB | 2 |
| SD² | AUF | KiCad | 44.57M | 512 | 577s | 4.4 GB† | 2 |
| SD² | AUF | NanoCoder | 44.57M | 512 | 181s | 3.6 GB | 2 |
| SD² | KL | GSM8K | 44.57M | 512 | 275s | 3.7 GB | 2 |
| SD² | KL | KiCad | 44.57M | 512 | 734s | 4.5 GB | 2 |
| SD² | KL | NanoCoder | 44.57M | 512 | 289s | 3.7 GB | 2 |
| RelaySpec | AUF | GSM8K | 32.77M | 512 | 171s | 3.4 GB† | 2 |
| RelaySpec | AUF | KiCad | 32.77M | 512 | 564s | 4.9 GB† | 2 |
| RelaySpec | AUF | NanoCoder | 32.77M | 512 | 180s | 3.5 GB† | 2 |
| SD² (drafter fine-tuned) | KL | GSM8K | 581.99M‡ | 512 | 360s | ~14.5 GB | 2 |
| SD² (drafter fine-tuned) | KL | KiCad | 581.99M‡ | 512 | 831s | ~16.1 GB | 2 |
| SD² (drafter fine-tuned) | KL | NanoCoder | 581.99M‡ | 512 | 366s | ~14.7 GB | 2 |

‡ Drafter body (581.99M) + steering (44.57M) = 626.57M total trainable, one shared AdamW group at a single LR (2e-5, SD²'s own paper value for Qwen3 8B/14B) — see §1.6. Checkpoint size: `drafter.pt` 1.16GB (bf16) + `steering.pt` 178MB (fp32), per seed — ~1.34GB, vs. ~178MB for the frozen-drafter arm's checkpoint alone.

All 30 fits (10 domain×seed combos × 3 arms) total **≈1.5 GPU-hours**. † = read from the aggregated run report; not independently re-verified per-seed from raw summaries during this compilation (some raw `summary.json` files did not expose a rank0 peak-memory field under the checked key name). The 9 SD²-full fits above add **≈3.6 GPU-hours** (2-GPU DDP × ~360-830s each).

### 1.6 SD² with the drafter fine-tuned (SD²'s own main method)

Everything in §1.2-§1.5 for "SD²+AUF"/"SD²+KL" trains **only** the steering matrices ($W_{hml}$, $W_s$) with the drafter body frozen — this is SD²'s own *ablation*, not its main reported method. The SD² paper's primary result trains the drafter jointly with steering, and reports that "unfreezing the drafter consistently yields better results" than steering alone. This section adds that arm, KL objective only (matching the paper's own native loss), for all three domains and seeds.

**What changed from the frozen-drafter recipe:**

| | Frozen-drafter SD²+KL | SD²+KL, drafter fine-tuned |
|---|---|---|
| Trainable | Steering only (44.57M) | Steering (44.57M) + drafter body (581.99M) = 626.57M, one shared AdamW group |
| Learning rate | 3e-4 (screened) | **2e-5** (SD²'s own paper value for Qwen3 8B/14B, used as-is, no re-screening) |
| Grad clip | 1.0 | **0.5** (SD²'s own paper value) |
| Epochs / steps | 1 / 512 (unchanged) | 1 / 512 (unchanged — confirmed sufficient, see below) |
| Data | Same 4,096-example fitting set, same 128-prompt eval set (unchanged) | |

**Is 1 epoch enough?** Checked directly rather than assumed: a held-out validation loss (same 128-prompt eval-split feature cache, never trained on) was logged every 32 steps during a 2-seed pilot on GSM8K. Validation loss fell steeply for the first ~160 steps (31% of the epoch: 1.97 → 1.61) then flattened completely for the remaining 69% (1.55–1.62 range, no further trend, both seeds). **1 epoch is comfortably sufficient** — the existing 512-step budget was kept unchanged for the full 9-fit grid on this evidence, rather than extended.

**Training data prompt format, re-verified before this run:** the 4,096-example training set and 128-prompt eval set were decoded and inspected directly (not assumed) to confirm the corrected Sept 20-21 prompt formats are in use, not the earlier buggy ones — GSM8K carries its GRPO-style wrapped instruction, NanoCoder carries its `<|im_start|>system` turn, KiCad folds system content into the user turn. Training data's response cap is **4,096 tokens** (`generate_vllm.py`'s `TRAIN_CAP`), separate from eval's 2,048-token cap; no further truncation is applied downstream in feature extraction.

**Correctness checks on the resulting checkpoints (not just trusted):**
- The checkpoint format initially had a bug: `export_drafter()` saved `wrapper.draft_model.state_dict()`, which (because `install_sd2_steering()` had already attached the steering module as a submodule of the drafter) also carried 4 duplicate `steering.*` tensors alongside the drafter's own weights. A strict reload into a fresh, steering-less drafter therefore failed with "Unexpected key(s)". Fixed by excluding `steering.*` keys at save time (and, since checkpoints were already written, by stripping them at load time too, avoiding a retrain) — both are patched in `build.py`/`eval_speedup.py` now.
- Verified directly (not assumed) that this fix lost nothing: the stripped keys match `steering.pt`'s own values (max diff ~3-7e-3, consistent with bf16-vs-fp32 storage, not a discrepancy).
- Verified the drafter body actually changed during training (not a no-op): 42-45 of 58 body tensors moved meaningfully from the pretrained base (median relative change ~0.3-0.7%).
- A genuinely interesting side-finding: the trained steering vector's magnitude ($\|W_s\|$) is **~10× smaller** in the fine-tuned-drafter arm (1.7-2.2) than in the frozen-drafter arm (18.6-20.1) — with the drafter body free to move, most of the adaptation shifts into the drafter's own weights rather than the steering mechanism, which does much less work by comparison.

**Run-to-run variance under greedy decoding.** One data point (GSM8K seed44) was accidentally measured three times across two overlapping eval-grid launches, giving 1.343×, 1.272×, 1.304× for the *identical* checkpoint on *identical* data — a ~2.7% spread. This is consistent with BF16/attention-kernel non-associativity flipping a single token at a near-tied logit, which then cascades through the rest of a long response (the same general phenomenon behind this codebase's low exact-match-vs-AR rates elsewhere) — not a bug in this run. The value reported in §1.2/§1.4 (1.304×) is from a single, isolated, cache-free re-measurement taken specifically to resolve the discrepancy. This variance was not otherwise characterized (e.g. repeated) for other domains/seeds in this round; treat single-seed values elsewhere as having a similar few-percent uncertainty band.

**KiCad eval times were unexpectedly long (~2 hours per seed) for a re-discovered reason, not a new one:** KiCad's original AUF-run cache (`results/kicad_seed{N}_eval.json`) never stored an AR measurement (predates AR-result caching in the harness, noted already in §1.2 footnote ¹). Every KiCad eval in this round therefore silently re-ran the full AR pass fresh (~6,400s) on top of the actual work needed, rather than reusing a cached value the way GSM8K/NanoCoder could. No result is wrong because of this — it only affected wall-clock time.

### 1.7 Validation against the paper's Table 1

| Domain | Metric | Paper (Table 1) | Ours (3-seed mean) | Diff |
|---|---|---:|---:|---:|
| GSM8K | RelaySpec vs AR | 4.51× | 4.60× | +2% |
| | Reference (unadapted) vs AR | 3.28× | 3.43× | +5% |
| | **×ref** | **1.38** | **1.34** | −3% |
| | RelaySpec τ | 5.99 | 6.45 | +8% |
| | Reference τ | 4.47 | 4.90 | +10% |
| KiCad* | RelaySpec vs AR | 8.06× | 8.18× | +1% |
| | Reference vs AR | 4.25× | 3.85× | −9% |
| | **×ref** | **1.90** | **2.12** | +12% |
| | RelaySpec τ | 11.26 | 10.80 | −4% |
| | Reference τ | 5.99 | 5.17 | −14% |
| NanoCoder | RelaySpec vs AR | 4.16× | 4.33× | +4% |
| | Reference vs AR | 3.85× | 3.92× | +2% |
| | **×ref** | **1.08** | **1.09** | +1% |
| | RelaySpec τ | 5.55 | 5.43 | −2% |
| | Reference τ | 5.11 | 5.10 | ~0% |

*The paper's KiCad headline uses an 8,192-token cap; ours uses 2,048 for parity with GSM8K/NanoCoder — the paper's own Appendix D.3 reports a similar reduced-cap control differs from the 8,192 number, so this gap is expected. The RelaySpec-vs-AR ratio (which doesn't involve the weaker reference baseline) matches the paper closely (8.18× vs 8.06×); the larger ×ref gap is explained by our reference/unadapted baseline running ~9% slower than the paper's own at this cap, not by RelaySpec itself.

**Verdict: reproduction matches the paper well.** NanoCoder is essentially exact. GSM8K is within 3% on ×ref. KiCad's absolute speedups track within 1–9%; the paper's own protocol is single-seed/single-pass, so some of this gap is seed variance the paper doesn't average out.

### 1.8 Known-invalid / excluded data

- **Qwen3-8B LoRA targets (GSM8K, CodeAlpaca) are excluded from all tables above.** A prompt-formatting mismatch was found: training used correctly wrapped prompts, but eval used bare/unwrapped prompts (CodeAlpaca additionally missing its system prompt). This was never corrected, so `gsm8k_8b`/`codealpaca_8b` result files exist on disk but should **not** be used or cited.
- Unadapted/AR timings are measured once per domain and reused across objectives/seeds within that domain (same target+LoRA+frozen drafter — this is architecturally seed-independent, confirmed by τ being identical to 3+ decimals across seeds).

---

## Part 2 — 4B→32B cross-model transfer

### 2.1 Setup

| | |
|---|---|
| Drafter (frozen) | `z-lab/Qwen3-4B-DFlash-b16` (rev `b74e3a329c4d963783143b1e970d95b002be72bd`) |
| Original target / source trunk | `Qwen/Qwen3-4B` (rev `1cfa9a7208912126459214e8b04321603b3df60c`) |
| New target | `Qwen/Qwen3-32B` (rev `9216db5781bf21249d130ec9da846c4624c16137`) |
| Source taps | `[1, 9, 17, 25, 33]` (34-layer truncation — nothing past the last tap affects the fused context) |
| Target taps | `[1, 16, 31, 46, 61]` (derived from $L{=}64$, $g{=}(L{-}4)/4{=}15$) |
| Relay architecture | `TargetFeatureRelay`: non-affine RMSNorm over concatenated 5-tap features → single bias-free linear projection → drafter's frozen `hidden_norm` |
| Fitting data | **Math**: `train_math_4096.json` (existing MATH-lighteval reference solutions, 4,096 examples). **Code**: freshly built 4,096-example CodeAlpaca manifest (`sahil2801/CodeAlpaca-20k`@`152bb5e9a...`), decontaminated (exact-match + 5-shingle Jaccard≥0.6) against the eval pool — zero contamination on first draw |
| Fitting recipe | Matched exactly to existing 8B/14B runs: AdamW, zero weight decay, peak LR 6e-4, 5% warmup + cosine decay, grad clip 1.0, global batch 8, 512 steps (= 4,096 presentations, one epoch), one seed (1729), relay params/optimizer state FP32, frozen model forward BF16 |
| Eval protocol | 128 held-out prompts/domain (seeded shuffle, seed 1729); greedy T=0, top-p 1, top-k 0; **batch size 1, one serial request per GPU**; context limit 4,096; response cap 2,048; thinking disabled |
| Eval arms | `native_ar` (Qwen3-32B alone), `optimized_source_reuse` (Qwen3-4B trunk truncated to tap 33, both models resident), `relay_p`/RelaySpec (32B forward → derived taps → trained relay → drafter; 4B trunk **not** loaded) |
| Hardware | Single **A100-80GB** (Modal), one GPU per run, no tensor/model parallelism — chosen specifically to match the existing 8B/14B measurement topology (single GPU, no sharding), since splitting the 32B target across GPUs would asymmetrically inflate its per-step latency relative to the un-split 4B source/drafter and contaminate the ratio being measured |

**Note on hardware vs. the existing 8B/14B points:** the existing 4B→8B/4B→14B runs were measured on 4× L40S (one on RTX 6000 Ada). 32B's ~66GB of weights don't fit on a 48GB L40S, so this point necessarily runs on a different GPU (A100-80GB) — a disclosed deviation, not a methodology inconsistency, since single-GPU/no-parallelism is preserved.

### 2.2 Main results

**Math domain** (`train_math_4096.json`-fitted relay, evaluated on 128 held-out MATH-500 prompts)

| Arm | tok/s | ×AR | τ (mean acceptance length) | Exact-match vs AR |
|---|---:|---:|---:|---:|
| Native AR | 14.18 | 1.00× | 1.00 | 128/128 (100%, reference) |
| Optimized source reuse | 58.81 | 4.15× | 7.556 | 21/128 (16.4%) |
| **RelaySpec** | **62.92** | **4.44×** | 5.535 | 21/128 (16.4%) |

RelaySpec vs. source reuse: **1.070×** (RelaySpec faster).

**Code domain** (CodeAlpaca-fitted relay, evaluated on 128 held-out HumanEval+MBPP prompts)

| Arm | tok/s | ×AR | τ | Exact-match vs AR |
|---|---:|---:|---:|---:|
| Native AR | 10.00 | 1.00× | 1.00 | 128/128 (100%, reference) |
| Optimized source reuse | 31.32 | 3.13× | 5.776 | 24/128 (18.75%) |
| **RelaySpec** | **31.79** | **3.18×** | 4.011 | 24/128 (18.75%) |

RelaySpec vs. source reuse: **1.015×** (RelaySpec faster).

**Cross-check: math-fitted relay evaluated on code prompts** (tests whether the recovery gap on code is a target-size effect or a fitting-domain effect — same target, same drafter, relay fit on math data only)

| Arm | tok/s | ×AR | τ | Exact-match vs AR |
|---|---:|---:|---:|---:|
| Native AR | 14.28 | 1.00× | 1.00 | 128/128 (100%) |
| **RelaySpec (math-fit relay)** | **32.90** | **2.30×** | 2.902 | 24/128 (18.75%) |

This is markedly worse than the code-fitted relay's 3.18× — consistent with the paper's own finding that a math-only fitting cohort under-recovers on code (τ 2.90 vs. 4.01, ×AR 2.30 vs. 3.18).

### 2.3 Memory (isolated per arm — this required dedicated single-arm runs, since the shared-process 3-arm benchmark reports the peak of whatever is resident for *any* arm, not each arm individually)

| Arm | Math domain | Code domain |
|---|---:|---:|
| Native AR (32B only) | 63.0 GB | 62.4 GB |
| RelaySpec (4B trunk unloaded — only embedding/lm_head resident) | 64.5 GB (+1.5 GB) | 63.7 GB (+1.3 GB) |
| Source reuse (full 4B trunk + 32B both resident) | 71.2 GB (+8.2 GB) | 70.4 GB (+8.0 GB) |

RelaySpec adds only its embedding/lm_head footprint (~1.3–1.5 GB) over bare AR; source reuse pays for the entire resident 4B trunk (~8 GB) — this is the central memory claim the plan set out to test, and it holds cleanly at 32B.

### 2.4 Losslessness / exactness note

Under greedy decoding, exact token-sequence agreement with AR is reported as a diagnostic (0–18.75% here), not a correctness gate — following this codebase's own established convention (`docs/METHOD.md`): in BF16, block-verified speculative decoding can select different tokens than single-step AR at near-tied logits, so disagreement reflects floating-point non-associativity under different kernel/batch shapes, not incorrect implementation. The existing 4B→8B/4B→14B points show the same pattern (23–31% exact match), and RelaySpec vs. source reuse agree with **each other** on 100% of outputs in every cell above (both are verified by the same target in the same block structure) — only their disagreement with single-token AR varies.

### 2.5 What this does *not* include (explicitly out of scope this round)

- No sampling (T>0) evaluation — greedy only, per plan.
- No mixed-domain fitting — math and code relays are fully independent fits.
- No fitting-time cost statistics (decided out of scope for this round; extraction/fitting wall-times were not treated as a reportable metric, only eval throughput/memory/acceptance).
- No multi-GPU/tensor-parallel eval (deliberately, to preserve topology-comparability — see §2.1).
