# Reply to Reviewer aBh8 — DRAFT (do not post; [slots] are filled only from logged runs)

We thank the reviewer for pressing on the comparison that matters. We agree it belongs in the main text: in the revision
the drafter-LoRA comparison moves from Appendix Table 21 into Section 4, with every method tuned under the same budget.
We ran eight new controlled experiments. They show where the two approaches are equivalent, and where RelaySpec does
something drafter LoRA cannot.

## W1: drafter LoRA vs. RelaySpec maps

**1. Drafter LoRA cannot transfer a drafter to a new target model; RelaySpec's maps are what make it possible.**
When the new target has a different hidden width (Qwen3-8B ← Qwen3-4B: 4,096 vs 2,560), the drafter cannot read the new
features at all, and a LoRA on its layers does not change that. We built the strongest drafter-LoRA alternative we
could: a rank-128 drafter LoRA trained with AUF (the same objective, data and schedule as our LoRA-target fits, learning
rate selected on a development split) behind a fixed input projection. Throughput relative to the native Qwen3-8B
drafter, on the Table 3/4 prompts:

| Qwen3-8B ← Qwen3-4B | MATH | GSM8K | Code | Chat | HM |
|---|---:|---:|---:|---:|---:|
| Drafter LoRA behind a fixed rectangular-identity projection | 0.39 | 0.40 | 0.23 | 0.38 | 0.33 |
| Drafter LoRA behind a fixed random (Xavier) projection | 0.41 | 0.43 | 0.23 | 0.39 | 0.34 |
| Map and drafter LoRA trained together (AUF, identity init) | 0.89 | 0.94 | 0.47 | 0.64 | 0.68 |
| RelaySpec maps (reconstruction, same data) | 0.99 | 0.98 | 0.83 | 0.87 | 0.91 |
| RelaySpec map only (closed-form least squares) | 0.97 | 0.95 | 0.82 | 0.89 | 0.90 |
| RelaySpec map (closed form) + drafter LoRA | **1.04** | **1.10** | **0.87** | **0.95** | **0.98** |

Behind any fixed data-free projection, random or identity, drafter LoRA runs at a third of native speed. The choice of
projection does not matter (0.33 vs 0.34). Letting the token objective train a map jointly with the LoRA doubles that
(0.68), but it stays below RelaySpec's reconstruction-fitted maps (0.90–0.91). With RelaySpec's map, even in closed form,
transfer works, and a drafter LoRA on top adds a further gain (0.98). The map, fitted by reconstruction, is the necessary
component; drafter LoRA is complementary.

**[STALE — A3 (LR 3e-3 added, pre-registered as primary) changes this: direct update ΔF HM 1.443 vs maps 1.440 (ΔF KiCad 2.088→2.341 at 3e-3); LoRA r16 1.484, r64 1.460. Rewrite after the author decides the framing.]**

**2. Same-width LoRA targets, every method tuned.** Table 21 used one learning rate for all arms. We re-ran it with each
method's learning rate selected on a development split ({3e-5, 1e-4, 3e-4, 1e-3}) and two training subsets, on the test
prompts:

| Method | Params | GSM8K | KiCad | NanoCoder | HM |
|---|---:|---:|---:|---:|---:|
| RelaySpec maps | 32.8M | 1.386 | 2.198 | 1.105 | 1.441 |
| Direct fusion-projection update | 32.8M | 1.326 | 2.088 | 1.113 | 1.408 |
| Drafter LoRA r16 / r64 / r128 | 4.6–36.7M | 1.36–1.40 | 2.07–2.44 | 1.08–1.14 | 1.441–1.464 |
| Drafter LoRA r256 | 73.4M | 1.446 | 2.302 | 1.135 | 1.495 |

After tuning, maps and drafter LoRA are comparable on same-width targets (the two training subsets differ by up to ±0.06
in a single cell); only the largest LoRA (2.2× the maps' parameters) is clearly ahead. The maps remain ahead of the
tuned direct fusion update (answering UbxB and 24zd).

**3. The maps work at the default learning rate; drafter LoRA needs a sweep.** At the paper's single learning rate
(1e-4), on the test prompts: KiCad 2.144 for the maps vs 1.922 (LoRA r128) and 1.738 (LoRA r64); HM 1.423 vs 1.437 and
1.393. Drafter LoRA reaches its tuned numbers only at 1e-3, the top of the grid, i.e. after a four-run sweep.

**4. At equal size.** Rank-768 factorized maps (19.7M parameters, half of LoRA r128) reach HM 1.465 against 1.464 for
LoRA r128 and 1.441 for LoRA r64 (each against its own campaign's native drafter; within about 3% of a common
reference).

**5. Serving.** vLLM 0.28 has no LoRA path for the drafter (only the target is LoRA-wrapped), so per-request drafter LoRA
is not available off the shelf. We implemented it on vLLM's own multi-LoRA (Punica) kernels and verified it against the
merged LoRA. With the three LoRA targets served together (one shared drafter, per-request adapters), aggregate throughput
over the native drafter is 1.84/1.77/1.80/1.83/1.87× for per-request maps at 1/4/8/16/32 clients (reproducing Figure 4)
and 1.71/1.74/1.76/1.81/1.89× for per-request drafter LoRA: the maps are 7% faster at one client and at parity from 4 to
32 clients, although the LoRA drafter has the higher acceptance length (11.3 vs 10.9). The per-step adapter cost explains
this: 0.26 ms for the maps' single grouped projection versus about 4.4 ms for the LoRA (projections in every layer plus
per-request routing metadata). Per target, the maps also take less memory (65.5 MB vs 73.4 MB) and fold into the drafter
6× faster (4.3 ms vs 27.3 ms to merge a LoRA).

**6. A second drafter family.** On EAGLE-3 (same data, Table 13 evaluator), the picture matches DFlash: at the default
learning rate the maps (HM 1.71 over the unadapted drafter; GSM8K 1.69, NanoCoder 1.46, KiCad 2.09, reproducing Table 13)
equal drafter LoRA r128 (1.70) and a parameter-matched LoRA r302 (1.71); a LoRA at its tuned learning rate (1e-3) is about
4% ahead (1.77).

**[Author decision: whether to add one sentence on the two controls that favour drafter LoRA — with very little data
(16–2,048 examples) and on other tasks than the one adapted to, drafter LoRA is as good or better (L4, L5). We will
report both in the appendix either way.]**

## W2: does the gain come mostly from KiCad?

RelaySpec increases τ on every LoRA target, and the size of the gain follows how far the target's outputs are from what
the drafter already predicts well. To test this out of sample, we added two new public Qwen3-4B LoRA targets chosen by a
fixed rule before any measurement (the most-downloaded adapters on the Hugging Face Hub passing written filters; domains
other than math, code and KiCad), with the paper's unchanged protocol:

| New target | RelaySpec × native | Drafter LoRA × native | τ native → RelaySpec |
|---|---:|---:|---|
| NACHA payment files | **2.42** | 2.38 | 5.85 → 14.53 |
| Medical Q&A | **1.36** | 1.36 | 4.80 → 6.59 |

The gain on NACHA (2.42×) exceeds KiCad's (2.09×), and medical Q&A, a prose domain, gains 1.36×. Across all seven LoRA
targets the maps speed up decoding by 1.05–2.42×; the smallest gains are on code, which the released DFlash drafter was
trained on. On EAGLE-3 the same maps also give large gains on code (NanoCoder 1.47×, Table 13).

## Q1: were the Table 6 baselines trained with the same loss?

No: in the submission each baseline used its published objective. We have now retrained both with AUF, using the
partner's original Table 6 code, rollouts, seeds and held-out prompts and changing only the loss, and re-measured
RelaySpec and the unadapted drafter in the same campaign (speedup over the unadapted drafter, mean of 3 seeds):

| Method (all trained with AUF) | Params | GSM8K | KiCad | NanoCoder | HM |
|---|---:|---:|---:|---:|---:|
| RelaySpec | 32.8M | 1.400 | 2.154 | 1.093 | **1.433** |
| SD² with drafter fine-tuning | 582.0M | 1.389 | 1.928 | 1.117 | 1.406 |
| OmniDraft (drafter LoRA r32) | 9.2M | 1.376 | 1.752 | 1.113 | 1.366 |

The reviewer is right that the loss matters: with AUF, SD² improves from 1.332 to 1.406 and OmniDraft from 1.225 to 1.366,
so part of the Table 6 gap came from the objective. With the loss held fixed, RelaySpec still has the highest HM
(+1.9% over SD², which trains 18× more parameters, and +4.9% over OmniDraft), leads on KiCad by 12% and 23%, matches on
GSM8K, and is about 2% behind on NanoCoder. We will replace Table 6 with this same-loss comparison.

Correction: Table 6 lists SD²'s fine-tuned variant at 626.6M trainable parameters; the correct count is 582.0M (the
537.4M drafter plus 44.6M steering; logs and staged weights). RelaySpec trains about 18× fewer parameters, not 19×; we
will correct this in the revision. **[Author decision: include this correction.]**

---
Sources: rebuttal/runs/{l1_lora_sweep, l1b_lowrank_maps, l45_maps_vs_lora, l6_crossmodel_lora, l9_serving_lora,
l7_eagle_lora, e9_new_targets, e4_baselines_auf}_20261107 (results.md / aggregates), plan.md.
