# Rebuttal: Reviewer 1TGT

Draft for the authors' review. Each section quotes the reviewer exactly, followed by our reply. Every number is in a
table; sources are noted in the comments at the end of each section (to be removed before posting).

We thank the reviewer for the positive assessment and the insightful questions.

## Weakness 1

> This paper uses feature reconstruction when replacing the target model, but the replacement may change output preferences and hidden features. When is feature alignment sufficient to maintain good acceptance, and when would direct supervision on the output of new targets also be needed?

Based on our empirical results: **feature alignment suffices when the target is replaced, and output supervision is
needed when the target is fine-tuned.** A replaced target computes different features.
Reconstruction maps them back into the space the drafter was trained on, and on same-family pairs the drafter's
proposals are then accepted almost as often as the native drafter's (Table 3). A LoRA-fine-tuned target keeps nearly the
same features but was trained to change its continuations, which no feature mapping can recover and thus output
supervision is needed. The paper's objective comparison (Table 22) shows this split. For target replacement the fit uses
NuminaMath (math) data, so MATH and GSM8K are in domain and Code and Chat are out of domain:

| Setting | Workload | Metric | Feature reconstruction | Output supervision (AUF) |
|---|---|---|---:|---:|
| LoRA fine-tuning (3 Qwen3-4B targets, each fit on its own data) | HM over GSM8K, KiCad, NanoCoder | Throughput × unadapted drafter | 1.052 | **1.376** |
| Target replacement (Qwen3-8B ← Qwen3-4B, NuminaMath fit) | MATH (in domain) | Throughput × native drafter | **0.998** | 0.884 |
| | GSM8K (in domain) | Throughput × native drafter | **0.990** | 0.911 |
| | Code (out of domain) | Throughput × native drafter | **0.828** | 0.385 |
| | Chat (out of domain) | Throughput × native drafter | **0.891** | 0.558 |

Reconstruction leads in domain and keeps working outside its fitting domain, where output supervision collapses.

**Combining reconstruction and output supervision** On Qwen3-8B ← Qwen3-4B we trained reconstruction + λ·AUF jointly on one NuminaMath fit, with the
same data, initialization, positions and schedule, and λ ∈ {0.1, 1} selected on a development
split. The first and last rows also show that the split holds when only the loss changes. Throughput relative to the
native drafter:

| Objective | MATH | GSM8K | Code | Chat | HM |
|---|---:|---:|---:|---:|---:|
| Reconstruction only | 0.993 | 0.979 | **0.831** | **0.867** | 0.912 |
| Reconstruction + 0.1·AUF (selected) | **1.015** | **1.041** | 0.811 | 0.854 | **0.920** |
| Reconstruction + 1·AUF | 0.988 | 0.932 | 0.593 | 0.693 | 0.767 |
| AUF only | 0.937 | 0.963 | 0.485 | 0.681 | 0.710 |

Once feature alignment is close to native, a small output term adds a further gain in domain: with λ = 0.1 the adapted
drafter exceeds the native Qwen3-8B drafter on MATH and GSM8K. Out of domain, reconstruction alone stays slightly ahead,
and a large output weight hurts everywhere. For target replacement, feature alignment is therefore the foundation,
and output supervision is a useful addition on top of it, not a substitute.

<!-- Sources: Table 22 = ICLR_v2/sections/objectives_table.tex; hybrid = rebuttal/runs/t1_objectives_20261107/results/tables.md (E5 rows; AUF only = E10b "AUF LR 1e-3"). -->

## Weakness 2

> Since the drafter receives only the fused features, what additional benefit does matching each feature stream provide beyond matching the fused context? Is this mainly intended for stable training or to improve transfer performance? (Equation (5))

**It improves transfer, not stability.** We ran the ablation with the canonical recipe (Qwen3-8B ← Qwen3-4B, 16,384
trajectories), changing only Eq. 5, and logged both terms throughout training. Throughput relative to the native drafter
and acceptance length (τ):

| Trained on | MATH | GSM8K | Code | Chat | HM × native | τ (geo. mean) |
|---|---:|---:|---:|---:|---:|---:|
| Both terms (Eq. 5) | 0.984 | **0.981** | **0.840** | **0.906** | **0.924** | **5.11** |
| Fused context only | **0.993** | 0.969 | 0.824 | 0.902 | 0.917 | 5.06 |
| Per-stream only | 0.972 | 0.975 | 0.832 | 0.889 | 0.913 | 5.06 |

| Trained on | Final per-stream error | Final fused-context error | Clipped updates |
|---|---:|---:|---:|
| Both terms (Eq. 5) | 0.083 | 0.143 | 28% |
| Fused context only | 19.3 | 0.137 | 0.4% |
| Per-stream only | 0.078 | 0.156 | 9% |

- **Not for stability.** Matching the fused context alone is the smoothest optimization, with almost no clipped updates.
- **For transfer.** With both terms the drafter has the highest acceptance length on every workload.
- **Why.** The fused context alone is under-determined: many sets of maps produce the same fused output. Fused-only
  training settles on maps whose individual streams are far from the original target's, at the same fused error. The
  per-stream term selects the solution in which every stream stays faithful, and that solution transfers better.
  Per-stream matching alone leaves the fused context worse, because the fused term weights errors by how much the
  drafter actually uses each direction.

**Across families**, the streams of the two targets do not correspond one-to-one, and the fused context, which is what
the drafter reads, is the better target. The same ablation on Llama3.1-8B ← Qwen3-4B (mixed 16,384-trajectory data,
unchanged recipe):

| Llama3.1-8B ← Qwen3-4B | MATH | GSM8K | Code | Chat | HM × native | τ (geo. mean) |
|---|---:|---:|---:|---:|---:|---:|
| Fused context only | **0.950** | **0.744** | **0.996** | 0.661 | **0.814** | **3.75** |
| Both terms (Eq. 5) | 0.919 | 0.709 | 0.960 | 0.661 | 0.792 | 3.65 |
| Per-stream only | 0.885 | 0.680 | 0.915 | 0.626 | 0.756 | 3.47 |

The per-stream term therefore serves transfer within a family, where streams correspond, and the fused-context term
alone is preferable across families. We will report both ablations in the revision.

<!-- Sources: rebuttal/runs/t1_objectives_20261107/results/tables.md (E6, fit diagnostics rows e6_*, optional E6 on T4);
T4 both-terms row = the E3 mixed fit (rebuttal/runs/e3_t4_mixed_20261107/results/comparison.md; HM computed from the four cells). -->

## Weakness 3

> RelaySpec assumes access to a pretrained drafter for a related model. When several drafters are available, what should guide the choice for a new target? Is a drafter trained for the same model family a reasonable default, or does selecting a suitable drafter require adapting and evaluating each candidate?

**A same-family drafter is a reasonable default, and candidates can be screened without training.**

1. **Same family first.** Transfer within a family reaches near-native throughput; across families it is lower
   (Table 3, same-dataset fits):

| Pair | Family | CodeAlpaca × native | Chat × native |
|---|---|---:|---:|
| Qwen3-8B ← Qwen3-4B | same | 0.936 | 0.993 |
| Qwen3-4B ← Qwen3-8B | same | 0.905 | 0.903 |
| Llama3.1-8B ← Qwen3-4B | different | 0.761 | 0.665 |

2. **Prefer the strongest drafter architecture available.** RelaySpec keeps a transferred drafter close to that
   drafter's native quality, so the choice of architecture carries over. For the Qwen3-8B target on MATH:

| Drafter adapted from Qwen3-4B | Native drafter for Qwen3-8B (tokens/s) | RelaySpec × native |
|---|---:|---:|
| DFlash | 219.8 | 0.999 |
| EAGLE-3 | 72.2 | 1.08 |

3. **Screen candidates with a closed-form fit.** The feature term of Eq. 5 is a per-stream least-squares problem, so a
   candidate drafter can be fitted in closed form, without any training run. Its context error predicts transfer
   quality across pairs and datasets (Pearson −0.91, Spearman −0.83; paper appendix):

| Pair | Dataset | Closed-form context error | × native |
|---|---|---:|---:|
| Qwen3-8B ← Qwen3-4B | CodeAlpaca | 0.167 | 0.936 |
| Qwen3-8B ← Qwen3-4B | Chat | 0.197 | 0.993 |
| Qwen3-4B ← Qwen3-8B | CodeAlpaca | 0.192 | 0.905 |
| Qwen3-4B ← Qwen3-8B | Chat | 0.231 | 0.903 |
| Llama3.1-8B ← Qwen3-4B | CodeAlpaca | 0.257 | 0.761 |
| Llama3.1-8B ← Qwen3-4B | Chat | 0.302 | 0.665 |

Selecting a drafter therefore does not require adapting and evaluating every candidate: a closed-form fit ranks them.

<!-- Sources: Table 3 = ICLR_v2/generated/samesame_rows.tex; DFlash native 219.79 tok/s = ICLR_v2/generated/crossarch.tex
(logged run, not in the submitted paper), DFlash 0.999 = Table 3 NuminaMath → MATH; EAGLE-3 = ICLR_v2/sections/controls.tex
(Table "EAGLE-3 transfer", 72.18 tok/s native, ratio 1.08); closed-form table = ICLR_v2/sections/theory.tex tab:theory-residual. -->

## Question 1

> Has a mixed domain fitting evaluation been conducted on the Qwen-to-Llama transfer at the same data? Does it substantially reduce the gap in Table 4?

**Yes, and yes.** We fitted Llama3.1-8B ← Qwen3-4B on exactly the mixed data of the Table 5 fit (the same prompts),
with the recipe unchanged. A mixed fit has the same size and number of updates as a per-workload fit, with a third of the
data from each domain:

| Fitting data | NuminaMath | CodeAlpaca | UltraFeedback chat | Trajectories | Updates |
|---|---:|---:|---:|---:|---:|
| Per-workload fit (Tables 3/4) | one domain only | | | 16,384 | 6,144 |
| One mixed fit | 5,462 | 5,461 | 5,461 | 16,384 | 6,144 |

On the original Tables 3/4 prompts, the single mixed fit removes most of the Table 4 gap of the NuminaMath fit and stays
close to the domain-matched fits (cells marked * were measured for this rebuttal with the paper's checkpoints):

| Llama3.1-8B ← Qwen3-4B, original prompts | NuminaMath fit | Domain-matched fit | One mixed fit |
|---|---:|---:|---:|
| MATH | **0.946** | **0.946** (NuminaMath) | 0.919 |
| GSM8K | **0.710** | **0.710** (NuminaMath) | 0.709 |
| LiveCodeBench | 0.653 | 0.950 (CodeAlpaca) | **0.960** |
| CodeAlpaca | 0.512 | 0.761 (CodeAlpaca) | **0.767** |
| Chat (canonical evaluator, Table 4) | 0.527 | **0.670*** (Chat) | 0.661 |
| Chat (matched harness, Table 3) | 0.521* | **0.665** (Chat) | 0.652 |

On all 480 Spec-Bench prompts (Table 5 protocol), throughput relative to the native drafter:

| Pair | Math fit | Chat fit | One mixed fit |
|---|---:|---:|---:|
| Qwen3-8B ← Qwen3-4B | 0.946 | **0.998** | 0.994 |
| Llama3.1-8B ← Qwen3-4B | 0.621 | **0.712** | 0.705 |

The mixed fit closes most of the cross-domain gap of Table 4 and is within a point of the best single-domain fit on
Spec-Bench. The remaining distance to native is a property of the cross-family pair itself, which the closed-form context
error above also shows, not of the fitting data.

<!-- Sources: rebuttal/runs/e3_t4_mixed_20261107/results/comparison.md and specbench/results/comparison.md;
W2C cells (0.670*, 0.521*) = rebuttal/runs/w2c_t4_chat_cells_20261109; Table 5 = ICLR_v2/generated/specbench_rows.tex (mixed 0.994),
math/chat fit Spec-Bench values for Qwen3-8B ← Qwen3-4B = ICLR_v2/audit/sources/specbench_summary.json (not in the submitted paper). -->
