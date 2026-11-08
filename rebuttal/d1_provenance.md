# D1 — which design choices used which prompts (answers UbxB Q2, 24zd Q3)

Sources are the project's own records, quoted where possible. "Table 3–4 cohorts" = the 128-prompt MATH/GSM8K/LiveCodeBench/Chat
confirmation cohorts in `experiments/dflash_phase2_20260913/data/workloads/` (Phase 2 T1 sweep).

| Design choice | Where chosen | Prompts that informed it | Overlap with Table 3–4 prompts |
|---|---|---|---|
| Map placement: added per-stream linear maps before the frozen fusion (vs replacing the fusion), linear (no extra RMSNorm), Xavier init, per-stream + fused-context loss, one-in-four (25%) prompt+response positions, AdamW LR 1e-3, 3 epochs, final checkpoint | Cross-size study, Qwen3-8B ← Qwen3-4B (`experiment_logs/dflash_cross_size.md`, lines 17–63) | 128 NuminaMath **evaluation-reserve** problems, split off by SHA-256 order and disjoint from training (line 17) | **None** (different cohort) |
| Cross-model training size 16,384, 25% vs 50%/100% coverage, three epochs, LR 1e-3 confirmed, reconstruction (MSE) vs AUF/decaying CE for transfer | Phase 2 T1 sweep (`phase2.md` §6 "Recipe selection"; `phase2_results.md` lines 464, 499) | **Table 3–4 T1 cohorts** — recorded at the time: "these repeatedly inspected cohorts are development evidence"; "Selection on these benchmarks is exploratory, not an independent held-out confirmation" | **Yes (T1 only)** |
| Identity vs Xavier initialization (Xavier kept) | T1 identity retry (`experiments/dflash_identity_20260915`) | Table 3–4 T1 cohorts | Yes (T1 only; no change adopted) |
| T2, T3, T4 recipe | Not re-selected: "the same training recipe for T2–T4, with explicit handling of tokenizer alignment" (`phase2.md`) | — | **No selection on T2/T3/T4 prompts** |
| Matched-domain Chat/CodeAlpaca fits (Table 3 same-dataset columns) | Recipe unchanged; manifests and 4/128/128 warmup/development/confirmation splits frozen before fitting (`experiments/dflash_matched_domain_20260922/setup/data_contract.json`) | Confirmation cohorts used only for the final evaluation | **No selection** |
| LoRA-target recipe: AUF loss, 32 anchors, 4,096 examples, LR 1e-4, 512 updates, maps placement | Phase 1 / scaling sweeps (`scaling.md` lines 5–9; `expansion_results.md`) | The 128 held-out prompts per LoRA target (Table 2): "Results are exploratory, with repeated inspection of the same held-out cohort" | Not Table 3–4 (Table 2 prompts) |
| Fresh checks (Appendix A.2; rebuttal E2a) | — | Built after the recipe was frozen; never used for any choice | **None** |

**Summary for the response.** Map placement, initialization, position coverage and the loss form were chosen on a held-out
NuminaMath reserve that does not overlap Tables 3–4. The Table 3–4 T1 cohorts informed only the training size, coverage and
objective comparison for T1; T2–T4 and all matched-domain fits reuse that recipe without any re-selection. On prompts never
used for anything (E2a), the paper's checkpoints reach equal or higher ×native in 7 of 8 cells, including the T4 (cross-family)
and code cells (`runs/e2a_fresh_transfer_20261106/results.md`).
