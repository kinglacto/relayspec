# RelaySpec ICLR 2027 rebuttal — experiment plan

Submission 57326. Reviews: [`../iclr_review.md`](../iclr_review.md). Item-by-item status: [`tracker.md`](tracker.md). Existing evidence audit: [`evidence_inventory.md`](evidence_inventory.md).

- **Deadline:** ~2026-11-18 (reviews received 2026-11-06).
- **Scores:** UbxB 3, 1TGT 3, **aBh8 2 (weak reject)**, 24zd 3.
- **Goal:** answer every weakness and every question; move aBh8 to weak accept and lift UbxB/24zd confidence.
- **Compute:** Turing L40S, at most 4 concurrent assistant GPUs. Budget request: **~200 GPU-h estimated, 240 GPU-h with margin** (77 GPU-h currently remaining in `turing_budget.json`, of which 20 is a stale reservation to release).
- **Status legend:** TODO / RUNNING / DONE / BLOCKED.

---

## 0. Execution priority (user, 2026-11-07 23:00 IST): finish whole reviewers, most critical first

Goal: by Nov 9 morning, push complete replies for at least 2–3 reviewers.

| Order | Reviewer (score) | Still needed | Target |
|---|---|---|---|
| 1 | **aBh8 (2, weak reject)** | L1b factorized maps, L4, L5 (node08, tonight); E9+L8 then E4 (node09); L6 (after T1o cells), L9, L7 (node08) | Nov 8 night |
| 2 | **UbxB (3)** | E3 C2 (Llama mixed fit on MATH/GSM8K/Code/Chat) — everything else done | Nov 8 morning |
| 3 | **24zd (3)** | E3 C2; T1o E10 (loss-only); E3b (reverse pair fresh math/chat + Spec-Bench) | Nov 9 morning |
| 4 | **1TGT (3, conf 2)** | T1o E5/E6; E3 Spec-Bench; E7 | Nov 9–10 |

node08 queue order (Slurm nice): L1b (0) → L4/L5 (1) → E3 C2 (2) → T1o B2…C4 (3) → L6 → L9/L7 → L11 → E3 Spec-Bench (5) → E7, L10.
node09 order: E9 → E4 → E3b (each later gate chained after the previous package's jobs; max 2 GPUs).

**Update (user, 2026-11-08 20:55):** finish all of Phase 1 before the morning of Nov 9. L6b Qwen→Qwen (T1) is required. L6b Qwen→Llama (T4) has the lowest priority: it starts only after Phase 1 is fully done, but ahead of every Phase 2 item. E7 and L10 are dropped. The bridge diagnostic B0 runs on node09.

## 1. Ground rules (apply to every run)

1. **Real numbers only.** Every number in the rebuttal and revised paper comes from a logged run with a run directory, Slurm job ID and result JSON. Framing is chosen after results are in.
2. **Pre-registration.** Before any output is inspected, record in this file: fresh prompt IDs and their selection rule, sweep grids, dev/test split, selection metric and the rule for choosing the reported configuration. Fresh cohorts are never used for tuning.
3. **Fair comparisons.** Every method compared in a table gets the same data, loss (unless the loss is the variable), update budget, prompts, decoding contract (BF16 Transformers, greedy unless stated, 2,048-token cap, 128 prompts) and the same tuning grid.
4. **Selection protocol for sweeps.** Choose each method's learning rate on a 64-prompt dev split (one timing pass, plus τ); report the chosen configuration on the 128-prompt test set with 3 timing passes and two training subsets (43/44). Report the full sweep in the appendix.
5. **Reuse only when the contract matches.** Reuse saved native/AR baselines and checkpoints only when prompts, cap, backend, hardware and timing contract match (`research_operating_policy.md`).
6. **Repo policy.** New run directories under `rebuttal/runs/<id>_<date>/` locally and `~/spec_decode/rebuttal/<id>_<date>/` on Turing; immutable once artifacts exist; update `directory_structure.md`; one `experiment_logs/` entry per substantive experiment.

## 2. Reusable assets (verified on Turing 2026-11-06)

| Asset | Location | Used by |
|---|---|---|
| T1 matched-domain fits: Chat + CodeAlpaca × 3 seeds | `~/rebuttal_backup_20261006/node09/.../paper_expansion_20260919/fits/T1_subsetmatched_*` | E2a |
| T4 matched-domain fits: Chat + Code × 3 seeds; T4 NuminaMath subsets 43/44; T4 closed-form | `~/rebuttal_backup_20261006/node09/.../{dflash_matched_domain_t2_t4_20260923, ..._seed_extension_..., paper_expansion_20260919, ..._closed_form_...}` | E2a, E3, E5, E6, L6 |
| LoRA-target exports (Sep 12): maps_full, fusion_delta, body_r128, maps_r28/56/128 for math/KiCad/NanoCoder | `~/spec_decode/transformers_20260912_assets` | L1 reference points |
| AUF maps_full FP32 (math, KiCad, NanoCoder) | local `experiments/dflash_auf32_20260912/modules/*/maps_full/final.pt` | L1 reference |
| EAGLE-3 seed-42 exports (math, NanoCoder) + KiCad mapper | `~/spec_decode/eagle_seed42_stage`, backup `eagle_repeats_20260925/fit/subset43/gate/kicad` | L7 |
| Frozen data splits (matched-domain train/dev/confirmation) | `~/spec_decode/matched_submit`, local `experiments/dflash_matched_domain_20260922/data/frozen` | E2, E3 |
| Eval prompt sets, tokenizer bridge | `~/spec_decode/phase2_shared_audit` | E2, E3, L6 |

**Lost (scratch purged):** all T2 fits, T1 NuminaMath fits (original/43/44), Table 21 LoRA placement fits (subsets 43/44), all rollouts and features. Anything that trains must regenerate data (S1, S2).

## 3. Experiments

Columns: **Reviewer × point** = which review item it tackles; **Question answered** = the exact question the result settles.

### 3.0 Shared data (prerequisites)

| ID | What | Feeds | GPU-h | Status |
|---|---|---|---|---|
| S1 | Regenerate LoRA-target rollouts (vLLM, target LoRA active) and features for GSM8K, KiCad, NanoCoder on Qwen3-4B; 4,096 examples × subsets 43/44 + dev split | L1–L5, L10, E4, E10 | 8 | **DONE** 2026-11-07 (inside L1, 1.8 GPU-h) |
| S2 | Regenerate T1 (Qwen3-8B ← Qwen3-4B) NuminaMath rollouts/features, 16,384 examples | L6, E5, E6, E10 | 5 | **RUNNING** (`runs/t1_objectives_20261107`): G1a released; A2 dense + half capture running (58952–58955) |

### 3.1 Already done

| ID | Experiment | Reviewer × point | Question answered | GPU-h | Status |
|---|---|---|---|---|---|
| A1 | Singular values, numerical rank and condition number of each frozen fusion block F_i (4B and 8B DFlash), and of F_i F_iᵀ | UbxB W1/Q1; 24zd W1/Q1 | Is F_i full rank (same function class)? What preconditioning does the map parameterization impose? | 0 | **DONE**: 4B blocks rank 2526–2554/2560, κ 3.6e4–1.2e6; 8B rank 3938–4079/4096, κ 2.2e5–1.6e6; full fc κ 77/137 (`a1_fusion_spectra/fusion_spectra.json`) |

### 3.2 Independent (fresh-prompt) validation of transfer

| ID | Experiment | Reviewer × point | Question answered | GPU-h | Status |
|---|---|---|---|---|---|
| E2a | Pre-registered fresh cohorts (code: fresh CodeAlpaca + LiveCodeBench problems not in any prior split; plus math/GSM8K/chat) evaluated with **existing** T1 and T4 checkpoints vs native; recipe untouched | UbxB W2/Q2; 24zd W2/Q3 | Do near-native transfer results hold on prompts never seen during method development, including code and the cross-family direction? | 13 (rendered: 21.4) | **DONE** 2026-11-07, 8.52 GPU-h: fresh x native T1 Chat 1.006, CodeAlpaca 0.963, LCB 0.957; T4 MATH 0.971, GSM8K 0.708, LCB 0.951, CodeAlpaca 0.800, Chat 0.606 (`runs/e2a_fresh_transfer_20261106/results.md`) |
| E2b | One T2 (Qwen3-4B ← Qwen3-8B) fit with the frozen recipe (fixed before fitting), evaluated on the same fresh cohorts | UbxB Q2 ("at least one additional transfer direction"); 24zd Q3 ("reverse same-family") | Does the reverse same-family transfer hold on untouched prompts with the recipe fixed in advance? | 6 | **DONE** 2026-11-07, 6.2 GPU-h: fresh ×native CodeAlpaca 0.929, LiveCodeBench 0.912 (original prompts 0.946 / 0.891; paper 0.905 / 0.882); τ reproduces the paper (`runs/e2b_t2_refit_20261107/results.md`) |
| D1 | Provenance table: every design choice (positions, init, LR, epochs, data size, objective, anchors, placement) and which prompt cohort informed it | UbxB Q2; 24zd Q3 | Which method/hyperparameter choices were made using the Table 3–4 prompts? | 0 | **DONE** (`d1_provenance.md`) |

### 3.3 Drafter LoRA vs maps battery (L1–L10) — main attack on aBh8 W1

All arms: same rollouts (S1), AUF loss, 512 updates, global batch 8, same prompts; learning rate tuned per method on the dev split.

| ID | Experiment | Reviewer × point | Question answered | GPU-h | Status |
|---|---|---|---|---|---|
| L1 | Tuned head-to-head: LR ∈ {3e-5, 1e-4, 3e-4, 1e-3} for maps_full, maps_r128, fusion_delta, drafter LoRA r16/r64/r128/r256; 3 tasks × subsets 43/44 | aBh8 W1; UbxB W1/Q1; 24zd W1/Q1 | After each method is tuned, how do maps compare with drafter LoRA and with a direct fusion update? Is the Table 21 gap an LR artifact? | 45 | **DONE** 2026-11-07 (36.5 GPU-h incl. S1): test ×native HM (2 subsets, LR tuned per arm on dev) maps 1.441, direct F update 1.408, drafter LoRA r16/r64/r128/r256 1.444/1.441/1.464/1.495, maps+LoRA 1.433 (`runs/l1_lora_sweep_20261107/results.md`, `experiment_logs/2026-11-07_l1_lora_sweep.md`) |
| L2 | Matched parameters: maps_r128 (3.3M) vs drafter LoRA of equal size (≈r11), both tuned (inside L1 grid) | aBh8 W1 ("frozen drafter does not buy much") | At equal trainable parameters, which adaptation is better? | in L1 | **DONE** (in L1): rank-128 maps 1.081 vs LoRA r11 1.457 at equal size — maps lose |
| L3 | Combination: maps + drafter LoRA vs each alone (inside L1 grid) | aBh8 W1 | Do maps capture something drafter LoRA does not (complementarity)? | in L1 | **DONE** (in L1): maps+LoRA 1.433 vs maps 1.441 / LoRA r128 1.464 — no complementarity |
| L4 | Data efficiency: 16 / 128 / 512 / 2,048 examples, maps vs drafter LoRA r128 (tuned LR from L1) | aBh8 W1 | Which adapts better from few target trajectories? | 7 | **DONE** 2026-11-08: HM x unadapted by N (16/128/512/2048/4096): maps_full 0.856/1.049/1.203/1.360/1.404 vs LoRA r128 1.017/1.139/1.301/1.469/1.473; maps lead only at N=16 on GSM8K/NanoCoder (+0.037); KiCad N=16 maps 0.623; maps_r128 < LoRA r11 at every N — data efficiency does NOT favour maps |
| L5 | Off-task robustness: each task-adapted drafter evaluated on the other two workloads for the same LoRA target, vs unadapted | aBh8 W1 ("frozen drafter does not buy much") | Does rewriting the drafter backbone (LoRA) degrade it off-task more than changing only its input interface (maps)? | 7 | **DONE** 2026-11-08: off-task HM x unadapted maps_full 0.936 (4/6 cells < 0.98; KiCad-adapted on NanoCoder 0.759) vs drafter LoRA r128 0.993 (1/6 < 0.98) — maps specialize more; robustness does NOT favour maps |
| L6 | Cross-model: drafter LoRA behind (a) an untrained Xavier projection and (b) a fixed least-squares projection, AUF-trained, vs RelaySpec maps; T1 and T4 | aBh8 W1 ("frozen drafter does not buy much"); A-W1 scope | Can drafter LoRA handle a target replacement with a different hidden width? | 9 | **DONE (core)** 2026-11-08: T1 confirmation x native (same-campaign natives, A2): drafter LoRA behind untrained Xavier projection HM 0.343 (0.411/0.431/0.231/0.387); least-squares map alone 0.901; least-squares map + drafter LoRA 0.980 — LoRA cannot transfer without a map; t1o same-campaign RelaySpec reference cells pending |
| L7 | Second drafter family: maps vs drafter LoRA on EAGLE-3, 3 LoRA targets | aBh8 W1, W2 | Does the comparison hold on a different drafter architecture? | 5 | **DONE** 2026-11-08: EAGLE-3 HM x unadapted maps 1.708 (1.69/1.46/2.09, reproduces Table 13), LoRA r128 1.700, LoRA r302 (equal params) 1.709, LoRA r128 at LR 1e-3 1.773; maps at LR 3e-4 KiCad 2.10 — tie at default LR, tuned LoRA ~4% ahead |
| L8 | More targets: Qwen3-8B GSM8K and CodeAlpaca, plus the two new E9 domains, each with maps and drafter-LoRA arms | aBh8 W1 ("outside of KiCad there is no clear advantage"), W2 | Across 7 targets, where do maps lead, tie or trail? | 12 | **DONE** (two E9 targets): maps 2.416 vs LoRA 2.383 (NACHA), 1.360 vs 1.359 (medical), paper LR for both |
| L9 | Serving: vLLM 1/4/8/16/32 clients, three LoRA targets, per-request drafter LoRAs (S-LoRA/Punica-style) vs per-request maps; adapter memory per target; swap cost | aBh8 W1 ("can be swapped per request like S-LoRA") | Is per-request drafter LoRA as cheap to serve as per-request maps? | 5 | **DONE** 2026-11-08: aggregate x native, maps 1.84/1.77/1.80/1.83/1.87 vs per-request drafter LoRA 1.71/1.74/1.76/1.81/1.89 at 1/4/8/16/32 clients (maps +7% at c1, parity c4–c32; tau 10.9 vs 11.3); per-step adapter cost 0.26 vs ~4.4 ms; memory 65.5 vs 73.4 MB; fold 4.3 vs merge 27.3 ms; Fig. 4 reproduced |
| L10 | Temperature-1 runs and statistics (CIs, per-task significance across subsets/passes) for L1's best configurations | aBh8 W1 ("no clear advantage") | Are the differences statistically meaningful? | 3 | **DROPPED** (user, 2026-11-08: "no need of L10") |
| L11 | Efficiency frontier (size): truncate L1's tuned subset-44 full maps (W_i − I → best rank r, identity kept; r ∈ {16, 32, 64, 128, 256, 512}, no retraining) and measure test throughput on GSM8K, KiCad, NanoCoder; equal-size pairs with L1's LoRAs (maps r128 ≈ LoRA r11, r180 ≈ r16, r717 ≈ r64). Together with L4 (time ∝ data: 16–2,048 examples = 2–256 updates) gives the smallest size / training time / data at which maps match tuned drafter LoRA r128 | aBh8 W1 ("drafter LoRA comes close") | How small, fast and data-light can maps be and still match drafter LoRA? | 3.5 | TODO (after L1 G8; user request 2026-11-07) |
| L1b | Small maps, two families, L1 protocol unchanged (AUF, S1 data, LR grid on dev, subsets 43/44, test): (a) correction maps W_i = I + 2·B_i·A_i (B = 0 init) at r = 180 / 384 / 768 (4.6M ≈ LoRA r16, 9.8M ≈ ½ LoRA r64, 19.7M ≈ ½ LoRA r128); (b) factorized maps W_i = B_i·A_i (paper's rank-r kind, PCA init) at r = 384 / 768 | aBh8 W1 (size/efficiency); user request 2026-11-07 | Are maps competitive with drafter LoRA at equal or smaller size once they keep the identity? (L1's maps_r128 is a pure projection Q Qᵀ and scores 1.081) | ≈25 | **DONE (factorized maps)** 2026-11-08: test HM (own-campaign native) maps_r768 (19.7M) 1.465 [GSM8K 1.405, KiCad 2.384, NanoCoder 1.091] ≈ LoRA r128 (36.7M) 1.464, > LoRA r64 (18.4M) 1.441; maps_r384 (9.8M) 1.369 (NanoCoder 0.975); with L1's native the r768 HM is 1.419 (campaign drift ~3%). Correction maps in Phase 2 |
| L1x | LR grid extension for L1 (user approved 2026-11-08): add LR 3e-3 to the pre-registered grid {3e-5, 1e-4, 3e-4, 1e-3} for the main L1 arms (maps, direct fusion update, drafter LoRA r16/r64/r128/r256), same S1 data, dev selection rule, subsets 43/44 and test protocol; answers the "best LR at the grid edge" objection | aBh8 W1, UbxB W1, 24zd Q1 | Are the tuned baselines tuned enough? | 5–8 | **DONE** 2026-11-08 19:30 (`runs/l1_lora_sweep_20261107/results_a3.md`): 3e-3 won 5/18 dev cells (maps KiCad, ΔF KiCad, LoRA r16 GSM8K+KiCad, r64 KiCad); r256 at 3e-3 collapsed. Extended-grid test HM: maps 1.440, ΔF **1.443** (KiCad 2.088→2.341), LoRA r16 1.484, r64 1.460, r128 1.464, r256 1.495 |
| A1b | Side check (user, 2026-11-08; CPU only): do maps (merged F·W) and the direct update (F + ΔF) converge to the same merged fusion projection? From L1 subset-43/44 exports: cosine and relative distance of the learned updates, at tuned LRs and at equal LRs, vs the subset-to-subset yardstick, plus each update's energy share in F's near-null directions (σ < 1% σ_max) | UbxB W1, 24zd Q1 | Same solution or different solutions? | 0 | **DONE** 2026-11-08 (`a1_fusion_spectra/maps_vs_direct.json`). Different solutions: the learned updates have cosine 0.21–0.27 at tuned LRs (0.10–0.24 at equal LRs), below the same-method subset-to-subset yardstick on math/KiCad (maps 0.33/0.62, direct 0.37/0.64) and equal on NanoCoder (0.21). The maps update is 5–20× larger in norm and has 0.0% of its energy in F's near-null directions, vs 4.3–5.1% for the direct update (the F·Fᵀ preconditioner). Weight-space only; functional similarity on features not measured |
| X1 | Cross-width direct update vs maps (user, 2026-11-09), T1: (D) a new fusion projection G_i ∈ ℝ^{2560×4096} trained directly from the zero-padded extension [F_i | 0], Eq. 5 in G coordinates (per-stream contribution G_i h vs F_i h° + fused context); (M) maps from the matched init [I | 0], Eq. 5. LR {1e-4, 3e-4, 1e-3, 3e-3} on dev for both; E10b data setting; confirmation on 4 tasks | UbxB W1 (cross-width equivalence) | Does a directly trained cross-width projection match RelaySpec maps once tuned? | ~6–7 | **DONE** 2026-11-09 (`runs/x1_cross_direct_20261109/results/x1_results.md`). Original grid (both chose 3e-3): direct G HM 0.921 = maps 0.921. A1 grid incl. 1e-2 (user-approved): direct moves to 1e-2, HM 0.934 (τ 5.15) vs maps at 3e-3 0.921 (τ 5.06), +1.4% at a 3.3× larger LR; the maps are far less LR-sensitive (dev worst/best 0.70 vs 0.46) |
| X2 | Scale invariance (Proposition A) test (user, 2026-11-09): frozen fusion F rescaled to sF, s ∈ {8, 1/8}; maps at the s=1 LR, direct update at the s=1 LR and at s × LR; 3 LoRA targets, L1 data, L1 dev split | UbxB W1 | Does the direct update's best LR move with the scale of F while the maps' does not? | ~5 | **DONE** 2026-11-09 (`runs/x2_scale_invariance_20261109/results/x2_results.md`): geo-mean dev τ maps 7.19 → 7.16 / 7.14; direct same LR 7.11 → 6.20 / 6.84; direct LR × s 7.09 / 7.22 |
| X3 | Second drafter (user, 2026-11-09; EAGLE-3 chosen by the user): LR sweep {3e-5 … 3e-3} for maps and the direct update on Qwen3-4B EAGLE-3 (fusion gain 1.4 vs DFlash 9.4), 3 LoRA targets, L7 data, L1 dev split | UbxB W1 (practical advantage of maps) | Is the maps' best LR the same on a drafter with a 6.7× smaller fusion, while the direct update's moves? | ~20 | **DONE 18:45** (30/30 dev τ: 19 Turing node09, 11 Modal L40S incl. all KiCad; parity 64/64 + 16/16 rows identical; `results/X3_TABLE.md`). Geo-mean best LR: maps 1e-4 (DFlash 1e-4), direct 3e-4 (DFlash 1e-3); predictions 1–2 hold. History: RESUMED 17:15 (node08 ×4 after W2D was cancelled; dev τ evaluations moved to Modal, τ parity proven) — was PARTIALLY DONE, PAUSED (user, 2026-11-09 15:10): gate passed; 14/30 fits done (all math/NanoCoder of lane 1, KiCad 3e-5/3e-4/3e-3 maps + 1e-4 direct running); 12 eval releases written, 0 dev evals done (first one cancelled); 27 jobs held on Turing (`scontrol hold`), resume with `scontrol release` |
| X4 | NACHA + medical (E9 targets) LR sweep {3e-5 … 3e-3}, maps and direct update, own 64-prompt dev split (`build_dev_split.py`) | UbxB W1 (fewer KiCad-like targets in the mean) | Does the L1 LR picture hold on two more LoRA targets? | ~7 | **CANCELLED in Phase 1, moved to the top of Phase 2** (user, 2026-11-09 17:05: the tuned comparison already shows maps = direct, so two more LoRA targets are not worth it). Preflight passed (62187/62188); no fits run |
| X5 | Qwen3-8B LoRA LR sweep (user idea 2026-11-09, PARKED for later by the user): maps vs direct update, {3e-5 … 3e-3}, the paper's two Qwen3-8B LoRA targets (math/GSM8K, CodeAlpaca), 64-prompt dev split | UbxB W1 (third drafter, second model size) | Same result as Qwen3-4B DFlash? 8B DFlash fusion gains 16.6/11.8/13.7/10.6/5.3 (mean 11.6, all blocks full rank 4096; computed from z-lab/Qwen3-8B-DFlash-b16 @9b41424b), ×1.2 the 4B mean, so Proposition A predicts maps ≈1.5e-4 (grid 1e-4), direct ≈1.9e-3 (grid 1e-3 or 3e-3): a replication, not a new scaling test. Risk: 8B CodeAlpaca gain only 1.05×, flat optimum likely | 20 fits (84M params) + 20 dev evals; Turing only (no Modal) | **DONE 2026-11-10 00:20** (user restarted it 21:15; Turing node09 only, 4.74 GPU-h, 20/20 fits + 20/20 dev). Geo-mean best grid LR: maps 1e-4, direct 1e-3 (both grid predictions held; fitted optima 5.7e-5 / 7.2e-4, both ~2.5x below prediction; fitted direct/maps ratio 12.5 vs 10.6 at 4B). CodeAlpaca maps best at the 3e-5 edge, direct nearly flat (flagged risk). Caveat: 8B rollouts/features were purged, regenerated with the paper's E2 collector (vLLM), so X5 does not reproduce the Table 2 checkpoints. `runs/x5_qwen8b_lr_20261109/results/X5_TABLE.md` |
| W2C | Missing cells of the UbxB W2 fitting-domain tables (user, 2026-11-09): (1–2) MATH/GSM8K workload-matched fit = the NuminaMath fit (table fix, no run); (3) T4 Chat fits (3 seeds) on the Table 4 Chat cohort; (4) T4 NuminaMath fits (subsets 43/44) on the Table 3 Chat cohort — existing checkpoints, evaluation only, + one native pass per cohort | UbxB W2 | Fill every "—" with a measured value | ~1.6 | **RUNNING** 2026-11-09 15:15 (`runs/w2c_t4_chat_cells_20261109`, jobs 62154–62160) |
| W2P | UbxB W2 robustness evaluations (user, 2026-11-09): W2E 3 dashed cells (reverse-pair mixed fit, original MATH/GSM8K/CodeAlpaca, 3 passes); W2C starred cells passes 2–3; W2F Llama single-domain Spec-Bench passes 2–3; E2a fresh cells 3-pass rerun (Modal) | UbxB W2 | Make every W2 value a 3-pass mean | — | **PARTIALLY COMPLETE, PAUSED (user, 2026-11-09 17:30) for W1/X3**: W2E 12/18 done (passes 0–1 all cells, math pass 2 running), 4 jobs held; W2C/W2F 22 jobs held, 2 cancelled; E2a Modal rerun stopped. Resume with `scontrol release` |
| W2D | Missing cells (5–6) of the UbxB W2 Spec-Bench table: Qwen3-4B ← Qwen3-8B single-domain math fit and chat fit (16,384 each, paper recipe) on Spec-Bench; the paper's T2 checkpoints were not preserved, so new rollouts + features (≈21,800 beyond E3b's mixed rows) and 2 new fits are needed | UbxB W2 | Same as W2C, for the reverse pair | ~7 | **CANCELLED** 2026-11-09 17:15 (user removed the reverse-pair Spec-Bench row from UbxB W2; W2D jobs cancelled mid-collection, partial data left on node08) |
| L6b | Map + drafter vs drafter-only (user, 2026-11-08), T1 (Qwen3-8B ← Qwen3-4B) and T4 (Llama-3.1-8B ← Qwen3-4B): (a) drafter-only = W fixed at a rectangular identity-style init (not Xavier), drafter LoRA r128 trained (AUF); (b) map + drafter = the same W init, trained jointly with drafter LoRA r128. Same data, LRs and evaluation as L6. T4 needs the cross-tokenizer token objective + a new dense Llama capture (L6 README: ≥ 1 day of engineering + ~10 GPU-h) | aBh8 W1 | Is the drafter-LoRA failure under a width change an artifact of the random projection? What does training the map add on top of a drafter LoRA? | T1 ~6–8; T4 ~10+ | **T1 DONE** 2026-11-09 00:35 (`runs/l6_crossmodel_lora_20261107/results_l6b.md`; dev chose 1e-3 for both): drafter LoRA behind a frozen rectangular-identity W HM 0.332 (Xavier 0.344); map + LoRA trained jointly (AUF) 0.683; vs RelaySpec maps 0.912 (data-matched) / 0.922 (canonical), maps+AUF alone 0.710, least-squares map + LoRA 0.983. **T4 pending** (lowest priority after Phase 1; design only: 1–1.5 days of engineering, 10–14 GPU-h) |
| L1c | **Efficiency frontier (top priority, user 2026-11-07):** smallest map size × fewest training examples reaching drafter LoRA's full-data speedup (targets: LoRA r128 HM 1.464, r64 HM 1.441). Correction maps r180/r384 and LoRA r16/r64 at N = 128/512/2048 (L4 protocol, N/8 updates, each method's dev-selected LR); full maps / LoRA r128 at small N from L4; full-data points from L1/L1b; plus test evals at the paper's default LR 1e-4 (untuned) | aBh8 W1 | Do maps reach LoRA's speedup with fewer parameters, fewer examples or less training time? | ≈15 | **MOVED TO PHASE 2** (user, 2026-11-07; built on correction maps) |

### 3.4 Baselines with matched loss

| ID | Experiment | Reviewer × point | Question answered | GPU-h | Status |
|---|---|---|---|---|---|
| E4 | Retrain OmniDraft (drafter LoRA r32) and SD² with drafter fine-tuning using AUF; same rollouts, 512 updates, 3 seeds, Table 6 fresh prompts. Existing: SD² frozen + AUF HM 1.249 | aBh8 Q1 | With an identical loss, does RelaySpec still beat SD² and OmniDraft? | 13 | **DONE** 2026-11-08: all AUF, same campaign: RelaySpec 1.433 (1.400/2.154/1.093), SD²-FT 1.406 (1.389/1.928/1.117), OmniDraft 1.366 (1.376/1.752/1.113); AUF lifts SD²-FT 1.332→1.406 and OmniDraft 1.225→1.366; RelaySpec still leads HM (+1.9% / +4.9%), trails NanoCoder ~2% |

### 3.5 Cross-model transfer: objectives and data

| ID | Experiment | Reviewer × point | Question answered | GPU-h | Status |
|---|---|---|---|---|---|
| E3 | T4 (Llama3.1-8B ← Qwen3-4B) mixed-domain fit (Spec-Bench recipe: math + code + chat, 16,384 examples), evaluated on MATH, GSM8K, Code, Chat and Spec-Bench **+ Spec-Bench (480 q, all 6 categories; user request 2026-11-07): AR, native, mixed fit, and single-domain T4 references** | 1TGT Q1; 24zd W2 (Llama chat 66.5%) | Does mixed-domain fitting close the cross-family gap in Table 4? | 20 | **DONE** (fit + 4 workloads 2026-11-07; Spec-Bench T4 DONE 2026-11-09 00:15: mixed fit 0.705 ×native / 1.83× AR, chat fits 0.712, NuminaMath fits 0.621, native 2.60× AR; outputs 480/480 identical) |
| E3b | T2 (Qwen3-4B ← Qwen3-8B) mixed-domain fit with the Table 5 recipe fixed in advance (same 16,384 mixed ids), evaluated on Spec-Bench (480 q, 6 categories) and on the E2a fresh MATH/GSM8K/Chat cohorts (+ code if cheap) | UbxB W2/Q2; 24zd W2/Q3 (reverse same-family on untouched prompts beyond code; mixed-fit Spec-Bench for the reverse pair) | Does the reverse transfer hold on fresh math/chat prompts and on Spec-Bench with one mixed fit? | ≈17 | **DONE** 2026-11-08 (49/49 evaluation jobs, 0 failed): one mixed T2 fit, fresh ×native MATH 0.974, GSM8K 0.957, Chat 0.956, LCB 0.876, CodeAlpaca 0.895; Spec-Bench 0.946 (2.46× AR; native 2.60×); original Chat 0.913, original code 0.868. Fresh MATH outputs = native on 127/128 (others 128/128). Results: `runs/e3b_t2_mixed_20261107/results/` |
| B0 | T4 bridge false-rejection diagnostic (user approved 2026-11-08): log every T4 proposal vs the target argmax on 32 prompts per task with E3's mixed fit; text-level agreement vs token-level acceptance gives the upper bound on τ recoverable by any tokenization fix (context-aware re-encoding, OmniDraft-style n-gram cache). Pre-registered rule: ≥5% τ upper-bound gain on chat (or task mean) → build and evaluate the improved bridge (B1, ~4–6 GPU-h); else report the bound | 24zd W2 (Llama chat), 1TGT Q1, OmniDraft comparison | How much of the cross-family gap is tokenization artifacts rather than drafter error? | ≤0.5 | **NOT STARTED**: the preparing agent was stopped on 2026-11-08 and no package exists. Restart only on user request |
| E5 | Hybrid objective: reconstruction + AUF (joint, weighted) on T1 and T4 | 1TGT W1 | When does feature alignment suffice, and when does output supervision on the new target help? | 5 | **DONE** 2026-11-09 (`runs/t1_objectives_20261107`): λ=0.1 (dev-selected) HM 0.920 vs reconstruction-only 0.912 vs AUF-only 0.710; MATH 1.015, GSM8K 1.041 (> native), code 0.811, chat 0.854; λ=1 HM 0.767. T4 version in Phase 2. **Passes 1–2: DEFERRED by the user (2026-11-09 21:10).** Modal L40S passes 1–2 (39/40 runs, tau identical to Turing on all) were too noisy in throughput (11 cells differ from pass 0 by >0.03, e.g. λ=1 GSM8K 0.932 vs 1.053) and are NOT used; the 1TGT table keeps pass-0 values. Log: `modal_setup/t1o_passes/launch_main.log`. To redo later on Turing, preferably same-GPU per workload (as L1 A5) |
| E6 | Eq. 5 ablation with identical recipe: per-stream only / fused-context only / both; T1 and T4 | 1TGT W2 | What does per-stream matching add beyond fused-context matching: stability or transfer quality? | 9 | **DONE** 2026-11-09: T1 both 0.924 / fused-only 0.917 / per-stream-only 0.913 (τ 5.11/5.06/5.06; fused-only 0.4% clipped vs 28%; per-stream error 19.3 vs 0.08). T4 (on E3 mixed data): fused-only τ 3.75 (HM 0.814) > both 3.65 (≈0.79) > per-stream 3.47 (0.756) |
| E10 | Loss-only swap: hold data, init, positions, LR schedule fixed; vary only the loss (AUF / decaying CE / MSE) for (a) LoRA targets and (b) T1 | 24zd W1b/Q2 | With everything else fixed, does the loss alone explain why LoRA adaptation and cross-model transfer need different supervision? | 10 | **DONE** 2026-11-09: loss-only grid (8,192, Xavier, 3,072 updates): at 1e-3 MSE25 0.912, MSE32 0.866, decaying CE 0.725, AUF 0.710; at 1e-4 MSE25 0.785, CE 0.615, AUF 0.599 (MSE32 1e-4 via O1). Recipe table D2 |
| D2 | Table of exact recipe differences behind Table 22 | 24zd Q2 | Which training settings differ between the objective recipes? | 0 | **DONE** 2026-11-08 ([d2_recipe_differences.md](d2_recipe_differences.md)): LoRA block AUF vs CE already loss-only (MSE50 also changes positions); cross block rows differ in loss, LR (1e-3 vs 1e-4) and supervised positions (all/50% vs 32 anchors); data, init, schedule identical |

### 3.6 Choice of source drafter

| ID | Experiment | Reviewer × point | Question answered | GPU-h | Status |
|---|---|---|---|---|---|
| E7 | Adapt two source drafters to one target: Llama3.2-3B ← Qwen3-4B DFlash vs existing Llama3.2-3B ← Llama3.1-8B (T3); test whether a short-fit loss / context error predicts the final ranking | 1TGT W3 | What should guide the choice of source drafter; does a cheap proxy avoid adapting every candidate? | 9 | **DROPPED** (user, 2026-11-08: "drop E7 no need"); 1TGT W3 answered in text. Package `runs/e7_source_choice_20261107` kept, never launched |

### 3.7 Task generality

| ID | Experiment | Reviewer × point | Question answered | GPU-h | Status |
|---|---|---|---|---|---|
| E9 | Two new public Qwen3-4B LoRA targets in new domains (maps + AUF, vs unadapted; drafter-LoRA arm in L8) | aBh8 W2 | Does RelaySpec only work well on particular tasks such as KiCad? | 9 | **DONE** 2026-11-08: rule-selected new targets, maps x native NACHA 2.416 (tau 5.85→14.53), medical 1.360 (4.80→6.59); drafter LoRA r128 (same LR) 2.383 / 1.359; across all 7 LoRA targets maps give 1.05–2.42x (`runs/e9_new_targets_20261107`) |

## 4. Text-only answers (existing evidence)

| Reviewer × point | Answer source |
|---|---|
| aBh8 W2 (KiCad dominance) | τ rises on all five targets (Table 2); EAGLE-3 1.67/2.05/1.47× (NanoCoder 1.47×); code headroom limited because the released drafter was trained on CodeAlpaca; plus E9/L8 |
| UbxB W2 (0.777× NuminaMath→CodeAlpaca) | Matched-domain fit reaches 0.936 (Code) / 0.993 (Chat) for T1 (Table 3) |
| 1TGT W1 | Context error vs throughput Pearson −0.91; reconstruction fails on LoRA targets (outputs change); plus E5 |
| 1TGT W2 | Closed-form feature-only keeps 97–99.6 % of iterative; old context-only 1.015 vs both 1.025; plus E6 |
| 1TGT W3 | Fit loss / context error order T1 < T2 < T4 like ×native; same-family default; plus E7 |
| 24zd Q2 (recipe differences) | D2 |
| UbxB Q2 / 24zd Q3 (provenance) | D1 |

## 5. Paper revision (10-page rebuttal limit)

- Move drafter-LoRA comparison (L1–L3 tuned results) into Section 4; keep sweeps in the appendix.
- Add fresh-cohort results (E2) and provenance (D1) to the transfer section / Appendix A.2.
- Add E3 (T4 mixed) to Section 4.3; E4 to Appendix A.1 / Table 6; E5, E6, E10 to the ablation appendix; E7 and A1 to the analysis appendix; E9/L8 to Table 2 or a new table.
- Keep all existing checks (`build.sh`, `verify_evidence.py`) passing; add checks for every new number.

## 6. Budget

| Block | IDs | GPU-h |
|---|---|---|
| Shared data | S1, S2 | 13 |
| Fresh-prompt validation | E2a, E2b | 19 |
| Drafter LoRA vs maps battery | L1–L10 | 93 |
| Matched-loss baselines | E4 | 13 |
| Cross-model objectives and data | E3, E5, E6, E10 | 44 |
| Source-drafter choice | E7 | 9 |
| New LoRA targets | E9 | 9 |
| **Total estimate** | | **200** |
| **Request (20 % margin)** | | **240** |

Unit costs used (measured, `ICLR_v2/audit/fit_times.json`, `cost_data.json`, `experiments/fresh_cohort_20260925/README.md`): LoRA-target fit 0.15 GPU-h; cross-model fit 0.60; KiCad end-to-end 2.89; T1 end-to-end 5.04; one workload × 128 prompts × 3 passes ≈ 0.4; fresh two-workload package 14.45 (incl. AR).

At 4 GPUs, 200 GPU-h ≈ 50 h of wall time plus queue waits.

## 7. Schedule

| Dates | Work |
|---|---|
| Nov 6–7 | Pre-register cohorts, grids and selection rules (this file). Launch S1, S2 and E2a. Draft D1, D2 and text-only answers |
| Nov 8–10 | L1–L3 sweep, E2b, E4, E10(a) |
| Nov 10–12 | E3, E5, E6, E10(b), L6, E7 |
| Nov 12–13 | L4, L5, L7, L8, E9, L9, L10; buffer for reruns |
| Nov 13–15 | Rebuttal text for all four reviewers; paper revision |
| Nov 16–17 | Full review, consistency and number checks; post |

Priority if anything slips: E2a → L1–L3 → L6 → E4 → E3 → L4/L5 → E10 → E6 → E5 → L9 → E7 → L7/L8/E9 → L10.

## 8. Risks

| Risk | Mitigation |
|---|---|
| Tuned drafter LoRA matches or beats maps on same-width targets (L1) | Lead with L6 (width change), L4 (data efficiency), L5 (off-task robustness), L2 (matched parameters), L9 (serving); report L1 as a table |
| Old serving test favoured drafter LoRA (0.87×, older mapper) | Run L9 before writing the serving claim |
| Fresh cohorts show weaker transfer (E2) | Report with matched-domain context and D1 provenance; never retune on fresh prompts |
| Queue waits on Turing | Launch S1/S2 immediately; priority order above |
| Budget overrun | Track in `turing_budget.json`; stop low-priority items first |

## 10. Phase 2 (conditional, last priority, requires explicit user approval before any launch)

- **X4 (top of Phase 2; moved from Phase 1 by the user on 2026-11-09):** learning-rate sweep, maps vs direct update, on the two E9 LoRA targets (NACHA, medical), own 64-prompt dev split. Package `runs/x4_e9_lr_20261109` is built, pre-registered and preflight-passed (62187/62188); 20 fits + 20 dev evals (~7 GPU-h, node09, E9 features 916 GB). Start only with explicit approval.
- **L1b correction maps + L1c efficiency frontier** (moved here by the user on 2026-11-07): correction maps W = I + 2·B·A at r = 180/384/768 and the size × data frontier against LoRA r16/r64. Package ready (`runs/l1b_lowrank_maps_20261107`, stage 1 correction-map arms + stage 2); 10 correction-map dev runs exist unread. Do not launch without the user's approval.

| ID | Experiment | Reviewer × point | Condition to start | Est. | Status |
|---|---|---|---|---|---|
| E5-T4 | Hybrid reconstruction + λ·AUF for Qwen3-4B DFlash → Llama-3.1-8B (T4). Needs new cross-tokenizer AUF loss code (the paper's token objectives exist for T1 only) and a dense Llama feature capture; λ chosen as in T1 E5 | 1TGT W1 (cross-family case) | (1) T1 E5 shows that adding output supervision helps (or is informative) on Qwen3-4B → 8B; (2) all phase-1 experiments finished; (3) budget remains; (4) **the user explicitly approves** | ≈1 day of engineering + 10–15 GPU-h | NOT STARTED — do not launch without user approval |

## 9. Pre-registration log

Fill before launching each run; do not edit after outputs exist.

| ID | Prompt IDs / selection rule | Grid | Selection metric | Registered on |
|---|---|---|---|---|
| E2a | 5 fresh cohorts × 128 (math, gsm, code=LiveCodeBench, chat=UltraChat, codealpaca) built by `runs/e2a_fresh_transfer_20261106/build_cohort.py` (seed 20260911, historical rule, repo-wide exposure exclusion incl. September fresh cohorts); cohort SHA-256 in `data/cohort_provenance.json`. Arms: 14 existing checkpoints (hashes verified against paper evaluation records) × 1 pass; native × 3 passes | — | none (eval only); ×native = mean over checkpoints / mean native over passes; all runs reported | 2026-11-06, before any output |
| E2b | | frozen T2 recipe | none | |
| L1 | dev 64 / test 128 per task | see L1 | dev throughput (tie-break τ) | |
