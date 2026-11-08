# E2b — T2 (Qwen3-4B ← Qwen3-8B) CodeAlpaca refit with the frozen recipe, fresh-prompt evaluation (ICLR rebuttal), 2026-11-07

**Purpose.** UbxB and 24zd asked for an untouched evaluation of another transfer direction with the recipe fixed in advance.
The paper's T2 checkpoints were lost with node scratch, so the paper's T2 CodeAlpaca matched-domain fit (selection seed
20260922) was re-run through the paper's unchanged pipeline and evaluated on the E2a fresh cohorts and the original prompts.

**Method.** `rebuttal/runs/e2b_t2_refit_20261107`: thin wrappers around `experiments/dflash_matched_domain_t2_t4_20260923`
(`run_pair_collection.py`, `build_fit_manifest.py`, `fit_matched.py` → `paper_expansion_20260919/fit_cross.py`,
`evaluate_matched.py`) and `paper_expansion_20260919/evaluate.py`; only HERE/paths/guards rebound. vLLM greedy generation
(seed 42, 4,096 cap), Transformers teacher-forced capture (25% positions), five Xavier maps, normalized per-stream + fused
MSE, 3 epochs / 6,144 updates, AdamW 1e-3, 5% warmup + cosine. Gates G1 (collection contract `61575f88…` identical to the
paper), G2 (manifest `63d6d559…` identical; fit contract formula reproduced), G3 (8 bounded eval preflights; contracts identical
except prompt/checkpoint/pass).

**Runs.** Collection 58485–58498, fit 58569–58571 (+58583 fetch retry), eval preflights 58572–58580, full evaluation in
`~/spec_decode/rebuttal/e2b/submitted_eval_full.txt`. GPU use 4.66 GPU-h.

**Results.** Fresh CodeAlpaca ×native 0.929 (τ 4.736/5.155), fresh LiveCodeBench 0.912 (5.593/6.442); original CodeAlpaca
0.946, original LiveCodeBench 0.891 (paper 3-fit means 0.905, 0.882). Reproduction: τ reproduced (4.9165 vs paper 4.9171;
5.4916 vs 5.5025); x native against the paper's September native denominators outside the ±0.03 band for CodeAlpaca (0.866 vs
0.916) because same-node absolute throughput is 5–8% lower today (verdict "tau reproduced, throughput outside band").
Details: `rebuttal/runs/e2b_t2_refit_20261107/results.md`.

**Operational notes.** Three evaluation jobs and one fetch failed within 1 s at a file-hash check during concurrent extraction;
checks now run under the extraction lock; failed jobs were resubmitted (README amendment).

**Disposition.** New checkpoint and small outputs preserved in `~/spec_decode/rebuttal/e2b/fetch/`; features on node08 scratch
are temporary.
