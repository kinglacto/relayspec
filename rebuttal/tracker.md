# ICLR 2027 rebuttal tracker — Submission 57326 (RelaySpec)

Reviews: `../iclr_review.md` (received 2026-11-06). Deadline: ~2026-11-18 (12 days).
Scores: UbxB 3, 1TGT 3, aBh8 2, 24zd 3. Rule: every weakness and every question gets an answer backed by real, logged results.

Status: TODO / RUNNING / DONE. Evidence column links to the run or document.

## Reviewer UbxB (3)

| ID | Item | Planned answer | Evidence needed | Status |
|---|---|---|---|---|
| U-W1 / U-Q1 | Map parameterization not isolated from optimization; tune direct fusion-update control; characterize F_i (rank, conditioning) | Report tuned LR sweep for direct fusion update (and drafter LoRA) vs maps; report F_i singular values / condition numbers and explain identity-initialized input-space correction as preconditioning | E1 tuned sweep; A1 F_i spectra (`a1_fusion_spectra/fusion_spectra.json`: 4B blocks rank 2526–2554/2560, κ 3.6e4–1.2e6; 8B rank 3938–4079/4096, κ 2.2e5–1.6e6; full fc κ 77 / 137) | A1 DONE; L1 DONE (tuned: maps HM 1.441 vs direct update 1.408, maps ahead on both subsets); reply drafted (`drafts_old/UbxB.md`) |
| U-W2 / U-Q2 | Fresh untouched cohort for code + another transfer direction, recipe fixed in advance; list design choices informed by Table 3–4 prompts | Pre-registered fresh cohort (code + MATH/GSM8K/Chat) for T1, T2, T4 using frozen recipe; provenance list of design decisions | E2 fresh cohort (`runs/e2a_fresh_transfer_20261106`); D1 provenance | E2a DONE (7/8 cells ≥ paper on fresh prompts; T4 Chat 0.606 vs 0.665, UltraChat confound); E2b DONE (reverse direction fresh 0.929 / 0.912); D1 DONE (`d1_provenance.md`) |

## Reviewer 1TGT (3)

| ID | Item | Planned answer | Evidence needed | Status |
|---|---|---|---|---|
| T-W1 | When is feature alignment enough vs output supervision on new target? | Context-error vs throughput correlation; hybrid reconstruction + AUF fit on T1 (E5); T4 hybrid only in plan Phase 2, conditional on T1 results and user approval | E5 hybrid objective (T1); existing Table 17; E3 | E5 T1 RUNNING (fits released 2026-11-08; eval preflight submitted); E5-T4 Phase 2 (needs approval) |
| T-W2 | Per-stream matching vs fused-context only (Eq. 5): stability or transfer? | Ablation: fused-only vs per-stream-only vs both, same recipe | E6 Eq. 5 ablation (+ existing context-only mapper if valid) | RUNNING (T1 fits released, eval preflight submitted; T4 arms fitting) |
| T-W3 | Choosing among several source drafters | Two source drafters adapted to one target + cheap proxy (fit/reconstruction loss on small probe) predicting final acceptance | E7 drafter choice | PREPARED (`runs/e7_source_choice_20261107`); waiting for user go-ahead to launch on node09 after E3b |
| T-Q1 | Mixed-domain fit for Qwen→Llama (T4); does it close Table 4 gap? | Run T4 mixed fit (Spec-Bench recipe) and evaluate on all workloads + Spec-Bench | E3 T4 mixed fit | E3 DONE (MATH 0.919, LCB 0.960, CodeAlpaca 0.767, Chat 0.652–0.661); Spec-Bench full RUNNING |

## Reviewer aBh8 (2)

| ID | Item | Planned answer | Evidence needed | Status |
|---|---|---|---|---|
| A-W1 | Drafter LoRA nearly matches maps (HM 1.418 vs 1.445); comparison buried in appendix | Move comparison to main text; tuned comparison; maps handle width change and reconstruction transfer where drafter LoRA cannot; serving/merge costs | E1 tuned sweep; E8 drafter-LoRA cross-model attempt + serving cost | DONE: L1, L1b, L4/L5, L6, L7, L9; reply drafted (`drafts_old/aBh8.md`, author decisions on L4/L5 and the SD² parameter correction) |
| A-W2 | KiCad dominates average gain; does it only work on particular tasks? | Per-task τ and throughput; EAGLE-3 per task; additional new LoRA targets in new domains | E9 new LoRA targets; existing Table 2 / EAGLE tables | DONE (NACHA 2.42×, medical Q&A 1.36×) |
| A-Q1 | Were Table 6 baselines trained with the same loss (OmniDraft reverse-KL vs AUF)? | Existing SD²+AUF (frozen) HM 1.249; add OmniDraft+AUF and SD²(fine-tune)+AUF | E4 baselines with AUF | DONE (same-loss HM: RelaySpec 1.433, SD²-FT 1.406, OmniDraft 1.366) |

## Reviewer 24zd (3)

| ID | Item | Planned answer | Evidence needed | Status |
|---|---|---|---|---|
| Z-W1a / Z-Q1 | Direct fusion-projection baseline not separately tuned | Same as U-W1 | E1 | DONE (L1; `drafts_old/24zd.md` Q1 filled) |
| Z-W1b / Z-Q2 | Table 22 compares whole recipes; loss-only comparison with data, init, schedule fixed | List exact recipe differences; run loss-only swap for LoRA and cross-model settings | E10 loss-only swap; D2 recipe table | D2 DONE (`d2_recipe_differences.md`); E10 RUNNING (all fits released, eval preflight submitted) |
| Z-W2 / Z-Q3 | Fresh-prompt evaluation for reverse and cross-family; which choices used Table 3–4 prompts; Llama chat 66.5% | Same as U-W2; T4 mixed fit for chat gap | E2, E3, D1 | E2a/E2b/D1/E3/E3b DONE (reverse pair one mixed fit: fresh MATH 0.974, GSM8K 0.957, Chat 0.956; Spec-Bench 0.946); 24zd W2/Q3 and UbxB W2 drafts filled |

## Experiments

Superseded: the full, priced plan (with L1–L10 replacing E1 and E8) is in [plan.md](plan.md). The table below is kept for the original IDs.

| ID | Experiment | Answers |
|---|---|---|
| A1 | F_i singular values, rank, condition number (CPU only) | U-W1, Z-W1a |
| E1 | LR/optimizer sweep for direct fusion update, drafter LoRA and maps on 3 LoRA targets; select on dev split, report on test | U-W1, Z-W1a, A-W1 |
| E2 | Pre-registered fresh cohort: code + math + chat for T1, T2, T4 with frozen recipe | U-W2, Z-W2 |
| E3 | T4 mixed-domain fit | T-Q1, Z-W2 |
| E4 | OmniDraft + AUF, SD² fine-tune + AUF | A-Q1 |
| E5 | Hybrid reconstruction + AUF for cross-model | T-W1 |
| E6 | Eq. 5 ablation: per-stream only / fused only / both | T-W2 |
| E7 | Two source drafters for one target + proxy metric | T-W3 |
| E8 | Drafter LoRA in cross-model setting; drafter-LoRA serving/merge cost | A-W1 |
| E9 | New LoRA targets in new domains | A-W2 |
| E10 | Loss-only objective swap (LoRA + cross-model) | Z-W1b |
| D1 | Provenance list: design choices informed by Table 3–4 prompts | U-W2, Z-W2 |
| D2 | Exact recipe differences behind Table 22 | Z-W1b |
