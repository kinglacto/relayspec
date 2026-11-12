# Consistency audit of the OpenReview rebuttals (Submission 57326), 2026-11-12

Read-only audit of `rebuttal/rebuttal_final/openreview/{general_response,UbxB,24zd,aBh8,1TGT}.md`.
File:line references below use the short names `GR`, `UbxB`, `24zd`, `aBh8` and `1TGT`.

**Paper reference.** I used the submitted PDF `ICLR_v2/relay.pdf` (Sep 26 17:03). It is the only build whose table numbers
match what the reviewers cite: Table 21 is the placement ablation and Table 22 the objective comparison. The committed
`ICLR_v2/main.pdf` (HEAD, commit `6b750301`) has a different appendix numbering, and there Table 21 is a fitting-time
table. The `.tex` sources in `ICLR_v2/sections` and `ICLR_v2/generated` agree with `relay.pdf` on every value checked.

Severity: **critical** means a contradiction a reviewer would see, or a wrong number. **Major** means misleading.
**Minor** means wording.

Counts:

| Section | Critical | Major | Minor |
|---|---:|---:|---:|
| 1 Cross-reply mismatches | 2 | 1 | 0 |
| 2 Within-reply issues | 2 | 6 | 7 |
| 3 Paper attribution | 1 | 2 | 0 |
| 4 Untraceable numbers | 1 | 3 | 1 |
| 5 Technical, typo and markdown | 0 | 7 | 22 |

---

## 1. Cross-reply mismatches

### 1.1 Mismatch table

| # | Sev. | Quantity | Values (file:line) | Source of each | Recommended fix |
|---|---|---|---|---|---|
| X1 | **critical** | RelaySpec maps, speedup over the unadapted drafter on the Qwen3-4B LoRA targets (GSM8K / KiCad / NanoCoder) | (a) UbxB:27 and 24zd:19: 1.386 / 2.191 / 1.105, HM 1.440. (b) aBh8:32: 1.436 / 2.075 / 1.113. (c) aBh8:50–52: 1.44× / 2.08× / 1.11×. (d) aBh8:82: 1.400 / 2.154 / 1.093, HM 1.433 | (a) `l1_lora_sweep/results_a3.md` (A3 extended grid; each target with its own dev-selected LR; 3 passes; subsets 43/44; Table 2 prompts). (b) Paper Table 21 (+43.6 / +107.5 / +11.3 %; shared LR 1e-4; E2 data). The aBh8 caption does not say this. (c) Table 21 again, rounded, but presented as "RelaySpec on all seven LoRA targets". Paper **Table 2 says 1.41× / 2.09× / 1.09×**. (d) `e4_baselines_auf/results.md`: E4 campaign on the partner's fresh Table 6 prompts, 3 seeds | Use a single value per protocol and name the protocol in every caption. **Table C (aBh8:50–52):** replace with the paper's Table 2 values, `1.41×`, `2.09×`, `1.09×`. The "1.05× to 2.42×" range is unchanged. **Table B (aBh8:27):** see X2. **Table E (aBh8:72):** caption fix in §2.4 |
| X2 | **critical** | Drafter LoRA r128 against the maps on the same-model LoRA targets | aBh8:31–32 uses Table 21's **shared-LR** values: LoRA 1.430 / 1.883 / 1.129, maps 1.436 / **2.075** / 1.113. KiCad and HM are bolded for the maps. UbxB:21 and 24zd:24 argue that **Table 21's shared learning rate is an optimization artifact**. With each method's LR tuned (L1, the experiment built for aBh8 W1), drafter LoRA r128 reaches 1.369 / **2.326** / 1.097, HM **1.448**, against 1.386 / 2.191 / 1.105, HM 1.440 for the maps (`l1_lora_sweep/results_a6.md`, 3 passes, LR 1e-3). The NACHA and medical rows (`e9_new_targets/results.md`) are also at the shared LR 1e-4, with only 1 pass for LoRA | Reviewers see every reply. aBh8 keeps the shared-LR numbers that favour the maps, while UbxB and 24zd say that same protocol is unfair to the non-map form. | **Recommended:** replace the Qwen3-4B part of aBh8 Table B with the tuned numbers and drop the bold. Exact rows: `\| Drafter LoRA (rank 128, 36.7M params) \| 1.369 \| 2.326 \| 1.097 \| 2.383 \| 1.359 \| 1.549 \|` and `\| RelaySpec maps (32.8M params) \| 1.386 \| 2.191 \| 1.105 \| 2.416 \| 1.360 \| 1.547 \|`. Caption: "**Table B.** Speedup over the unadapted drafter on LoRA fine tunes of Qwen3-4B. GSM8K, KiCad and NanoCoder: each method with its own learning rate selected on a held-out split, mean of two fits (the same protocol as the maps-versus-direct-update comparison). NACHA and medical (new): one shared learning rate (10⁻⁴), mean of two fits." The text at aBh8:25 ("on par … we claim no gain there") stays true. **Minimum alternative:** keep the values but caption them as "Table 21 protocol: one shared learning rate (10⁻⁴) for both methods", and add one sentence: "With each method's learning rate tuned, the two remain on par (HM 1.448 for drafter LoRA vs 1.440 for the maps on the three original targets)." |
| X3 | major | Qwen3-4B ← Qwen3-8B, in-domain CodeAlpaca fit on the **original** CodeAlpaca and LiveCodeBench prompts | UbxB:65–66 and 24zd:75–76: 0.946 / 0.891 (retrained fit). UbxB:76–77 (Table F), 1TGT:82 and the paper's Table 3: 0.905 / 0.882 | 0.946 / 0.891: `e2b_t2_refit/results.md`, same session as the native drafter. 0.905 / 0.882: paper Table 3. τ is identical (4.92, 5.49 vs 5.50) | The same fit on the same prompts differs by 0.041. In UbxB, Table F also bolds the mixed fit (0.911) as better than the in-domain fit (0.905), although Table E reports 0.946 for the same in-domain configuration. Add to the UbxB Table E caption and the 24zd Table E caption: "Its throughput ratio on the original prompts is higher than the paper's (0.946 vs 0.905, 0.891 vs 0.882) at identical τ, because the native drafter ran 8.4% slower in this session than in the paper's. Tables F and G use the paper's values." |

### 1.2 Confirmed consistent across replies (no action)

- **Llama chat 0.665 / 0.652:** UbxB:89, 1TGT:113 and 24zd:81 (0.665). Source: `e3_t4_mixed/results/comparison.md`. Exception: the 1TGT Chat row mixes prompt cohorts, see §2.5.
- **Spec-Bench mixed fits:** 0.994 / 0.946 / 0.705 and 2.49× / 2.46× / 1.83× appear the same in GR:14, UbxB:96–98, 24zd:93–98, aBh8:62–64 and 1TGT:119–120. Sources: paper Table 5, `experiments/specbench_t1_20260925/summary.json`, `e3b_t2_mixed/results/comparison.md` and `e3_t4_mixed/specbench/results/comparison.md`.
- **Fresh-prompt tables:** UbxB Tables D/E and 24zd Table E carry identical values. Sources: `e2a_fresh_transfer/results_3pass.md`, `results.md` (Chat rows) and `e2b_t2_refit/results.md`. UbxB omits the Qwen3-8B MATH row (from Appendix A.2), which is why the counts differ ("every cell but one" against "10 of the 11"). Both counts are correct.
- **Loss-only table:** 1TGT:25–26 and 24zd:42–44 are identical (`t1_objectives/results/tables.md`, LR 1e-3 rows). Training times are 15.3, 30.3 and 30.7 min (`results/summary.json`).
- **Parameter counts:**
  - 32.8M = 5 × 2560²;
  - 52.4M = 5 × 4096 × 2560;
  - 36.7M = 36,700,160;
  - 89.1M = 52.4 + 36.7;
  - 582M is from paper A.1;
  - 626.6M, 44.6M and 9.2M are from paper Table 6.

  All are consistent wherever they appear.
- **Ratios and ranges:**
  - "19×" = 626.6 / 32.8 = 19.1;
  - "about 8%" = 0.983 / 0.912 = 1.078;
  - "about 24%" = 0.696 / 0.912 = 0.763;
  - "70% more parameters" = 89.1 / 52.4 = 1.70;
  - "31% faster" = 1.376 / 1.052 = 1.308;
  - "10 of the 11" and "every cell but one" are both correct;
  - "1.05× to 2.42×" holds;
  - "1.50× to 4.38×" holds (Llama Translation 1.50, Qwen3-8B Math 4.38);
  - "2.91× to 3.83×" is consistent between GR:13 and aBh8:36, but untraceable (§4).
- **Recomputed HMs:** every HM printed in every table matches its row values to 3 decimals.

---

## 2. Within-reply issues

### Critical

**2.1 aBh8:79 and aBh8:85: false "(new)" label and false "same runs" claim.**
The row "SD², frozen drafter (new) | AUF" is **not new**. It is the paper's own Appendix A.1 result: `sd2_appendix.tex` gives HM 1.249 for steering alone with AUF, and `e4_baselines_auf/data/paper_reference.json` holds its per-seed values. aBh8:85 also says "All rows of Table E come from the same runs". In fact only SD² + FT (AUF), OmniDraft (AUF) and RelaySpec come from the E4 campaign. The KL rows and the frozen AUF row are from Table 6, measured in September with different unadapted references (`e4_baselines_auf/results.md`, "Source" column).

- At aBh8:79, replace `SD², frozen drafter (new)` with `SD², frozen drafter`.
- Replace aBh8:85 with: "- **The rows marked (new) and the RelaySpec row were measured together in one campaign, so they are directly comparable. The other rows are Table 6 and its Appendix A.1 AUF result.** We have updated the paper with these rows."

**2.2 1TGT:120: Llama chat-fit Spec-Bench is 0.713; the source says 0.712.**
`e3_t4_mixed/specbench/results/comparison.md` gives 0.712 ± 0.003, and `summary.json` gives `chat_fits.x_native` = 0.71172. The unsaved W2F passes have no results file. Replace with `**0.712**`. The sentence at 1TGT:122 stays true.

### Major

**2.3 UbxB:28, 24zd:20 and GR:10: the direct-update row and the maps row use different timing passes.**
Direct update 1.326 / 2.341 / 1.113 (HM 1.443) is **timing pass 0 only**. The maps row is 3 passes. `l1_lora_sweep/results_a4.md` labels the 3-pass direct update (1.371 / 2.335 / 1.132, **HM 1.470**) as "reported". Pass 0 is defensible, because it is the pass timed in the same session as the native drafter and the maps; passes 1–2 ran on a later day. However, the caption hides the choice, and a 3-pass number exists that favours the direct update by 2%.

Replace the caption at UbxB:23 with: "**Table B (new).** Speedup over the unadapted drafter, each form with its own learning rate (mean of two fits; every value timed in the same session as the unadapted drafter). Two later re-timings of the direct update on another day give HM 1.470."

Use the same caption at 24zd:15. GR:10 "match (HM 1.440 vs 1.443)" can stay.

**2.4 aBh8:72–82: Table E mixes two campaigns and drops the paper's RelaySpec row.**
The KL rows (Table 6, September) are shown next to the re-timed RelaySpec (1.433), which in Table 6 was **1.406**. Reviewer UbxB quoted that 1.406 as RelaySpec's HM. In this table 1.406 now appears as "SD² (AUF)", so a reader can think the numbers were swapped.

Add this row directly under the header: `| RelaySpec (linear maps), Table 6 | AUF | 32.8M | 1.339 ±.012 | 2.124 ±.041 | 1.092 ±.009 | 1.406 ±.004 |`. Its HM ± is computed from paper Table 7's per-seed values. Rename the last row `**RelaySpec (linear maps), re-timed with the new rows**`.

Replace the caption with: "**Table E.** Speedup over the unadapted drafter on LoRA fine tunes of Qwen3-4B (Table 6 prompts), mean ± standard deviation over 3 seeds. The first four and the frozen-drafter rows are Table 6 and Appendix A.1; the (new) rows and the re-timed RelaySpec row are one new campaign."

**2.5 1TGT:107–113: the Chat row mixes prompt cohorts.**
The NuminaMath-fit Chat value 0.527 is the paper's **Table 4** chat cohort and harness. The in-domain 0.665 and mixed 0.652 values are the **Table 3** (UltraFeedback) cohort. On the Table 4 cohort the mixed fit reaches **0.661** (`e3_t4_mixed/results/comparison.md`, row "Chat (Table 4 cohort)"). This breaks the "never mix cohorts" rule. Replace 1TGT:113 with:

`| Chat | 0.527 (Table 4 prompts) | **0.665** (UltraFeedback) | 0.652 (0.661 on the Table 4 prompts) |`

**2.6 1TGT:38–44: the HM × native column uses the non-headline timing and is not labelled.**
The HM column (0.935 ± 0.002 / 0.922 ± 0.002 / 0.920 ± 0.006) is X6B's "Earlier timing" block. In that block, both/fused and per-stream were timed in different sessions. X6B's pre-declared **same-session headline** gives 0.922 ± 0.019 / 0.908 ± 0.010 / 0.921 ± 0.006, which shows no throughput separation between both terms and per-stream. All the τ values are also on **32 development prompts per task**, not the Table 3 prompts: for comparison, paper MATH τ is 7.99 and here it is 7.49.

- **Recommended:** drop the HM column. The argument at 1TGT:36 and 1TGT:46 rests on τ, which does not depend on timing.
- Replace the caption at 1TGT:38 with: "We ran an ablation on Qwen3-8B ← Qwen3-4B (3 seeds, canonical recipe, only Eq. 5 changed). Acceptance length τ on 32 held-out development prompts per task (not the Table 3 prompts), mean ± standard deviation over seeds:"
- If the column is kept, use the same-session values and add "(throughput timed in one session)".

**2.7 aBh8:13–23: closed-form maps are called trained, and the bolding is misleading.**
- The column "Trained params" lists 52.4M for the closed-form row, and the caption at aBh8:11 says "The maps are trained with our reconstruction loss (closed form: …)".
- The whole gradient-descent row is bold, although its Chat 0.867 is below the closed-form row's 0.892 and every one of its cells is below the last row.

Fixes:
- At aBh8:13, rename the header to `Fitted params`.
- Replace the second sentence of aBh8:11 with: "The maps are fitted to our reconstruction loss: the closed form solves only its per-stream term by least squares, and gradient descent trains both terms of Eq. 5. Maps marked AUF are trained with AUF instead. The drafter LoRA (r128) is trained with AUF. Bold marks RelaySpec rows, not the best value."

**2.8 UbxB:33 and 24zd:26: the LR-sweep caption is wrong.**
The values are the **geometric mean of dev-split τ** (64 held-out dev prompts, subset-43 fit, one pass), not a plain "mean". I recomputed them from `l1_lora_sweep/results.md` and `results_a3.md`: maps at 1e-4 give (6.03·10.00·5.83)^(1/3) = 7.06. `x5_qwen8b_lr/results/X5_TABLE.md` mislabels this row "(5 targets)"; it is 3 targets.

Replace with: "Learning rate sweep on the Qwen3-4B DFlash drafter: acceptance length on 64 held-out development prompts per target (geometric mean over the three targets) at each learning rate."

### Minor

**2.9 UbxB:31 and 24zd:24: the "best learning rate" sentence does not match Table B.**
The text says the best LRs are 10⁻⁴ (maps) and 10⁻³ (direct update). Table B instead uses per-target selected LRs: maps KiCad 3e-3; direct update GSM8K 1e-3, KiCad 3e-3, NanoCoder 3e-4. Change "each form has its own best learning rate" to "averaged over the three targets, each form has its own best learning rate".

**2.10 aBh8:31–32: bolding is inconsistent.**
The maps' small wins are not bolded (GSM8K 1.436 vs 1.430, medical 1.360 vs 1.359), and the LoRA win on NanoCoder (1.129) is not bolded either. Either bold the best of each column or remove all bold; this becomes moot under the X2 fix.

**2.11 UbxB:79 and UbxB:90: the Mean rows are not bolded.**
The captions say "Bold: better of the two", but the Mean rows (0.923, 0.806) carry no bold. Bold them.

**2.12 UbxB:46: the column header names two tables, but every value is from Table 3.**
Replace `Original prompts (paper, Tables 3/4)` with `Original prompts (paper, Table 3)`. At UbxB:42, replace "Tables 3 and 4" with "Table 3".

**2.13 UbxB:44 and 24zd:67: the Chat fresh rows have 1 timing pass, the others 3.**
UbxB Table D, 24zd Table E: the Chat fresh rows (1.006, 0.606) are pass 0 only, while the other fresh rows are 3-pass means (E2a A3 was not run). Add to both captions: "Fresh values are means of 3 timing passes, except Chat (1 pass)."

**2.14 1TGT:62–66: the norm-table caption is wrong for one column and one row.**
"Median over held-out tokens" applies only to the second column. The first column is the median over the five streams of ‖W_i‖_F ÷ the least-squares ‖W_i‖_F, and the per-stream row is one seed (s42). Caption: "Map norm: median over the five streams (per-stream row: one seed; others: three seeds). Fused-vector norm: median over held-out tokens."

**2.15 1TGT:81–83: bold HM is used as a highlight, not as best.**
The HM is bold for the two same-family rows only. Either say "Bold: same-family pairs" or remove the bold.

---

## 3. Paper-attribution issues

### Critical

**3.1 aBh8:50–52: Table C's Qwen3-4B rows do not match paper Table 2 (see X1).**
The rows give 1.44× / 2.08× / 1.11×. Paper Table 2, which the reviewer quoted ("1.05× to 2.09× … (Table 2)"), gives 1.41× / 2.09× / 1.09×. Replace the three cells with `1.41×`, `2.09×` and `1.09×`. Caption: "…speedup over the unadapted drafter (Table 2 for the five original targets; the two new targets use the same recipe)."

### Major

**3.2 The repository's paper sources contain none of the claimed changes.**
`grep` of `ICLR_v2/sections` and `ICLR_v2/generated` finds no NACHA, ChatDoctor, "direct update" or "equivalent parameterization". Every "we have added" claim below therefore has to be checked against the revised PDF that will be uploaded.

**3.3 GR:21: the claim "Contribution: rewritten" conflicts with the frozen abstract.**
The claim reads "Contribution: rewritten around the finding that linear feature maps are enough to reuse a drafter". Under the standing rule, the abstract, Sections 1–3 and Figure 1 are frozen (hash-checked). Please confirm that this rewrite actually happened, or drop the bullet.

### Attributions checked and correct

| Claim | Location | Paper value |
|---|---|---|
| Table 21 gap | UbxB:21, 24zd:24 | +107.5% vs +36.7% |
| Table 22 LoRA rows | 24zd:46–54, 1TGT:18 | 1.376 / 1.353 / 1.052 and per-cell values |
| "Table 22 recipes also differed in learning rate" | 24zd:36 | Correct: 1e-4 vs 1e-3; positions also differ, see 5.1 |
| Table 3 cells | UbxB D/F/G, 24zd E, 1TGT W3 and Q1 | All match |
| Table 4 cells | 1TGT:109–113 | 0.653 / 0.512 / 0.527 |
| Table 5 | All replies | 2.49×, 0.994 |
| Table 6 rows | aBh8:76–81 | Values match; HM ± computed from Table 7 per seed (.011 / .026 / .020), frozen-AUF ±.008 from `paper_reference.json` |
| Table 14 | 1TGT:85 | EAGLE-3 1.08, 72.18 tokens/s |
| 219.8 tokens/s | 1TGT:85 | `generated/transfer.tex` and `mlp2.tex`, 219.79 |
| Appendix A.1 | aBh8:70, GR:12 | 582.0M |
| Appendix A.2 | 24zd:71 | MATH 1.003–1.007 vs 0.999 |

### Every "added to / changed in the paper" claim (confirm each against the revised PDF)

| # | File:line | Claim |
|---|---|---|
| P1 | GR:10, UbxB:11, 24zd:11 | Direct update added as an equivalent parameterization of RelaySpec |
| P2 | UbxB:21, 24zd:13 | Single-LR comparison (Table 21) replaced by the tuned comparison |
| P3 | UbxB:31, 24zd:24 | LR sweep added |
| P4 | GR:22 | Theory and ablations: equivalence, fusion ranks (UbxB Table A), tuned comparison, LR sweep, loss-only and Eq. 5 ablations |
| P5 | 1TGT:30, 24zd:36 | Transfer rows of Table 22 replaced by the loss-only comparison |
| P6 | 1TGT:68 | Three-seed Eq. 5 ablation with stability and map-scale measurements added |
| P7 | 1TGT:95, GR:23 | Drafter-choice guidance and the drafter-screening experiment added |
| P8 | UbxB:100, 1TGT:125, GR:23 | Fresh-prompt results (all three directions) and mixed fits for all three pairs added |
| P9 | UbxB:116, 24zd:85, GR:23 | List of design choices made on evaluation prompts added |
| P10 | 24zd:65 | Fresh-prompt results added |
| P11 | aBh8:9, GR:23 | Drafter-LoRA cross-model experiment (with jointly trained projection) and its ablations added (aBh8 Table A) |
| P12 | aBh8:25, GR:24 | Drafter-LoRA comparison moved into the main paper and extended to NACHA and medical |
| P13 | aBh8:36, GR:24 | Multi-target (different models) serving result added, "as the main serving result" |
| P14 | aBh8:44, GR:24 | Two new LoRA targets and the per-category Spec-Bench results added |
| P15 | aBh8:85, GR:24 | Table 6 updated with the AUF-retrained baselines |
| P16 | GR:21 | Contribution rewritten (see 3.3) |
| P17 | GR:26 | "We have added all of these to the paper. The method and the main experiments are unchanged." |

---

## 4. Numbers that could not be traced

| # | Sev. | Number(s) | File:line | Where I looked | Note / fix |
|---|---|---|---|---|---|
| U1 | **critical** | 2.91× to 3.83× (multi-model vLLM serving: Qwen3-4B + NanoCoder LoRA + Qwen3-8B on one drafter) | GR:13, aBh8:36 | Every `rebuttal/runs/*` package (including `l9_serving_lora`, which is the three-LoRA serving run: 1.77–1.87× over unadapted), `ICLR_v2/generated/crossserve.tex`/`denseserve.tex`, `experiments/*serv*`, `plan.md`, `tracker.md` | Only in the partner's `rebuttal/partner_rebuttal/openreview_markdown/rebuttal_aBh8.md:63` (3.83 / 3.59 / 3.39 / 2.91 / 3.34 at 1 / 4 / 8 / 16 / 32 clients). There are no raw records in this repository. Get the partner's run directory before posting. |
| U2 | major | Qwen3-4B ← Qwen3-8B mixed fit on the original prompts: MATH 0.929, GSM8K 0.940, CodeAlpaca 0.911 | UbxB:74, 75, 77 (and the Mean 0.912 at UbxB:79) | `w2e_t2_mixed_original_20261109/` holds only scripts and frozen prompt files, with no results. `e3b_t2_mixed/results/comparison.md` covers only code 0.868 and chat 0.913. `plan.md:103` says W2E was "12/18 done (passes 0–1 all cells, math pass 2 running)" and then paused | Copy the W2E outputs into the package. If they are fewer than 3 passes, add "(MATH, GSM8K, CodeAlpaca: 2 timing passes)" to the Table F caption. |
| U3 | major | 0.713 (Llama chat fits, Spec-Bench) | 1TGT:120 | `e3_t4_mixed/specbench/results/{comparison.md,summary.json}`: 0.712 (0.71172). `w2f_*` holds only sbatch files | Use 0.712 (see 2.2). |
| U4 | major | Gradient-norm variability 1.67 (per-stream, "mean over 3 seeds") | 1TGT:56 | `x6/results/X6_RESULTS.md` S2 has both / fused s43, s44 only (0.702 / 0.695, 0.232 / 0.255). `notes/eq5_optimization_theory.md:68` has s42 (both 0.71, fused 0.24, per-stream 1.88). No per-stream s43 / s44 CV in any results file | 0.70 and 0.24 reproduce as 3-seed means. 1.67 needs the per-stream s43 / s44 instrumentation to be aggregated. If it is unavailable, write "1.88 (one seed)". |
| U5 | minor | "≈ 330 tokens" supervised per sequence (reconstruction, 25% positions) | 1TGT:25, 24zd:36, 24zd:42 | Only indirect: X6 S1 has 250,330 positions over 772 trajectories, which is about 324 per trajectory | Acceptable as "≈ 330". Better: compute it from the E10b 8,192-record cache and cite it. |

**Resolved: the lead's untraced aBh8 Table B.** The first three targets are the paper's **Table 21**, converted from percent:

- maps: +43.6 / +107.5 / +11.3 % gives 1.436 / 2.075 / 1.113;
- drafter-transformer LoRA: +43.0 / +88.3 / +12.9 % gives 1.430 / 1.883 / 1.129.

The partner's draft says so (`partner_rebuttal/openreview_markdown/rebuttal_aBh8.md`, Table A caption: "GSM8K, KiCad and NanoCoder are from Table 21"). The final dropped that caption. NACHA and medical are from `e9_new_targets/results.md` (maps 2.416 / 1.360 at 3 passes; LoRA 2.383 / 1.359 at 1 pass; both at LR 1e-4). The HMs (1.528 / 1.550) recompute exactly.

**Traced numbers with provenance worth recording:**

- UbxB Table A comes from `rebuttal/a1_fusion_spectra/all_drafters_rank.json`.
- aBh8 Table A comes from `l6_crossmodel_lora/results_l6b.md` and `results_l6c.md`. The "random projection" row is the Xavier-init frozen projection, `xavier_r128`.
- 1TGT W2 values come from `x6/results/X6B_RESULTS.md` (earlier-timing block) and `x6b/x6b_scale_final_64064.json` (map and fused norms).
- 1TGT W3 values come from `e7_source_choice/results/E7b_RESULTS.md`.
- 24zd Table F (Qwen3-8B per-category ×AR) comes from `experiments/specbench_t1_20260925/summary.json` (`mapped_mixed`).
- The UbxB Table C values are fixed constants in `x5_qwen8b_lr/x5_audit.py:19`. They reproduce from the L1 dev logs.

---

## 5. Technical, wording, typo and markdown issues

### Major

**5.1 "Only the loss changed" is overstated, and the cleaner control already exists.**
Affected text: 24zd:36 ("**Only the loss changed (Table C)**"), 1TGT:21 ("only the loss changed") and GR:16. GR:16 does say "each loss on its own positions".

Reconstruction supervises about 330 positions and AUF 480 tokens at different places. The reviewer asked for a comparison that changes only the loss. E10b already ran reconstruction on **the same 32 anchors as AUF**: "MSE (Eq. 5, 32 resp. pos.) LR 1e-3", 0.959 / 0.938 / 0.769 / 0.827, HM **0.866**, 3.0 min (`t1_objectives/results/tables.md`; `d2_recipe_differences.md` calls it the loss-only arm). It still beats AUF (0.710) by a wide margin.

- Add this row to 24zd Table C and to the 1TGT W1 table: `| Reconstruction (same 32 anchors as AUF) | 480 tokens (32 blocks × 15) | 0.959 | 0.938 | 0.769 | 0.827 | 0.866 | 3 min |`. In 1TGT, omit the HM cell.
- Change the 24zd:36 bold lead to "**Only the loss changed (Table C):**" plus this sentence: "With the supervised positions also matched (reconstruction on the same 32 anchors), reconstruction still leads (HM 0.866 vs 0.710)."

**5.2 Equivalence is stated without its scope.**
Affected text: GR:10, UbxB:7–11 and 24zd:7–11. "Mathematically equivalent" holds for the **set of merged fusion matrices**. Two caveats:

- the per-stream term of Eq. 5 is defined on W_i h_i, so it exists only in the map parameterization;
- for a different width, W_i − I is undefined.

Add one sentence after UbxB:11 and 24zd:11: "The equivalence is between the sets of merged fusion matrices the two forms can express. The per-stream term of Eq. 5 is defined on the mapped features W_i h_i, so the maps are the natural form for reconstruction. For a target of another width, the merged block F_iW_i is itself any 2,560 × 4,096 matrix."

**5.3 GR:5: the 0.90 figure sits next to the Spec-Bench figure but measures something else.**
"…99.4% … on Spec-Bench, and even a closed form least squares fit with no training reaches 0.90 of its speed". The 0.903 is the HM over MATH / GSM8K / code / chat with a NuminaMath fit (aBh8 Table A), not Spec-Bench.

Replace with: "…reaches 99.4% of the native drafter's throughput on Spec-Bench, and even closed-form least-squares maps, with no gradient training, reach 0.90 of the native drafter's throughput (harmonic mean over MATH, GSM8K, code and chat)."

**5.4 GR:1 quotes four reviewers verbatim.**
This conflicts with the standing OpenReview rule of no reviewer quotes. Replace with: "We thank all four reviewers for their thoughtful and detailed reviews, and for recognising the practical adaptation interface, the value of linear adaptation at the target–drafter interface, the cost benefit of reusing drafters, and our choice of loss for the two settings."

24zd:1 also attributes a stronger claim than the reviewer made ("enough to reuse … across model sizes, families and fine tunes"). Replace with: "Thank you for the careful review and for recognising that linear adaptation at the target–drafter interface recovers substantial performance while the drafter stays frozen."

**5.5 UbxB:42/59 and 24zd:65: "within 0.02" is smaller than the session-to-session timing drift.**
E2b shows the same fit, on the same prompts and with identical τ, at 0.946 against the paper's 0.905. That is a 0.041 timing drift between sessions (see X3). A fresh-against-paper comparison is cross-session.

Add to the UbxB Table D caption and the 24zd Table E caption: "Fresh and original values were timed in different sessions (September and November)."

Before claiming anything stronger, check whether a τ-based comparison (mapped τ ÷ native τ, fresh against original) supports the same "all but one" reading. **I did not verify this, so do not add a τ sentence without computing it.**

**5.6 aBh8 W1: the S-LoRA per-request swapping point is not answered directly.**
The reviewer's specific claim is that a drafter LoRA can be swapped per request like the maps. `l9_serving_lora/results.md` and `plan.md:91` answer it: parity at 4–32 clients, maps +7% at 1 client, per-step adapter cost 0.26 vs about 4.4 ms. Add one bullet after aBh8:36: "- **Per-request swapping, as in S-LoRA:** for LoRAs of one base model, per-request drafter LoRAs and per-request maps reach the same server throughput at 4 to 32 clients in vLLM, and the maps cost 0.26 ms per drafter step against about 4.4 ms for a rank-128 LoRA. The maps' added value is serving targets of different width, which a drafter LoRA cannot."

**5.7 GR:16: "both terms together work best" holds for τ only.**
In the same-session timing the throughput is tied (0.922 / 0.921). Replace with "both terms together give the highest acceptance length, and the per-stream term keeps the scale of the maps in check."

### Minor (wording, typos, terminology)

| # | File:line | Issue | Replacement |
|---|---|---|---|
| m1 | UbxB:42 | "match with 0.02" | "match within 0.02" |
| m2 | UbxB:11, 24zd:11 | "Every fusion block … was empirically measured to have full rank, i.e. they were invertible; so the equivalence holds…" | "**We measured every fusion block of the three DFlash drafters to be full rank (Table A), so each is invertible and the equivalence holds for all of them.**" |
| m3 | 24zd:11 | "we have added direct update to the paper" | "we have added the direct update to the paper" |
| m4 | 24zd:22 | "…contribution:** Our claim" (capital after colon; UbxB:30 uses lower case) | "…contribution:** our claim" |
| m5 | GR:10 | "…tuning the direct update separately, which showed that the two forms are equivalent." Tuning cannot show an algebraic identity | "…tuning the direct update separately. The two forms are algebraically equivalent, and tuned separately they perform alike (HM 1.440 vs 1.443)." |
| m6 | GR:12 | "0.983 with a drafter LoRA added" (it is added to the closed-form maps, not to "our maps" at 0.912) | "and 0.983 when a drafter LoRA is trained on top of closed-form maps" |
| m7 | aBh8:7 | "maps fitted in closed form (per stream term of eq. 5) and then frozen, with a drafter LoRA trained on top with AUF, reaches 0.983" | "maps fitted in closed form (the per-stream term of Eq. 5) and then frozen, with a drafter LoRA trained on top with AUF, reach 0.983" |
| m8 | aBh8:11, aBh8:70 | ASCII "->" and the reversed arrow "Qwen3-4B → Qwen3-8B pair" (every other line uses target ← source) | aBh8:11: "**Table A. Qwen3-8B ← Qwen3-4B (Qwen3-4B DFlash drafter).**"; aBh8:70: "(for Qwen3-8B ← Qwen3-4B)" |
| m9 | aBh8:42 | "the released DFlash drafters were trained on CodeAlpaca so it already drafts code well" | "the released DFlash drafter was trained on CodeAlpaca, so it already drafts code well" |
| m10 | aBh8:68 | "RelaySpec still stays on par or slightly ahead" | "RelaySpec stays on par with or slightly ahead of both" |
| m11 | aBh8:34 | "which S-LoRA and other methods cannot" | "which S-LoRA cannot, since it serves LoRAs of one base model" |
| m12 | aBh8:70 | "retrain the full drafter for each new model (582M parameters)" (582M is the Qwen3-4B drafter; a drafter for a 4,096-wide target is larger) | "retrain a full drafter for each new model (582M parameters for the Qwen3-4B drafter alone)" |
| m13 | 1TGT:36 | "serves as a regulariser to prevent the per-stream vector's norm from increasing" (technically wrong: it bounds the maps' scale) | "acts as a regularizer that keeps the scale of the maps in check" |
| m14 | 1TGT:48 | double space "the  fused"; "Its MSE error is divided…" | "the fused"; "Its error is normalized by the norm of the original target's hidden state, which likely makes it spiky when that norm is tiny." |
| m15 | 1TGT:58 | "(~3.75x)", "~5x"; "the learned W matrix values" | "(about 3.75×)", "about 5×"; "the norms of the maps W_i" |
| m16 | 1TGT:85 | double space "which is  ~3×"; missing commas | "So DFlash, which is about 3× faster natively (219.8 vs 72.2 tokens/s), stays about 3× faster after transfer." |
| m17 | 1TGT:21 | "(of which, 15 tokens receive a loss)" | "(15 of which receive a loss)" |
| m18 | 1TGT:46 | "so empirically both-terms loss was the best" | "so the two terms together gave the highest acceptance length" |
| m19 | 1TGT:87 | "dataset (NuminaMath)/recipe held fixed" | "with the target (Llama-3.2-3B), fitting data (NuminaMath) and recipe held fixed" |
| m20 | UbxB:68 | "All mixed fits use the prompts of Table 5." (Table 5 is an evaluation table) | "All mixed fits use the mixed fitting data and recipe of Table 5." |
| m21 | All | Mixed spelling: "recognising / regulariser / normalises / initialisation" against "parameterization / summarized / regularizer"; "fine-tunes" (UbxB:1) against "fine tunes" elsewhere; "per stream" (aBh8:7) against "per-stream" | Pick one variety (US matches "parameterization") and hyphenate "per-stream", "closed-form", "least-squares" and "fine-tune(s)" consistently |
| m22 | UbxB:17–19 | "Rank of each block 2,560 (full)": the numerical rank at the default SVD tolerance is 2,526–2,554 (`all_drafters_rank.json`, `numerical_rank`); "full" is the exact FP64 rank | Caption: "…computed in double precision; every singular value is nonzero (exact full rank)." |

### Markdown and rendering

Nothing will break on OpenReview: tables have consistent column counts, `$…$` and `$$…$$` render, and SD² uses a Unicode superscript. Cosmetic points:

- 1TGT:76–87: the numbered items 1 / 2 / 3 are split by tables, so they render as three one-item lists numbered 1, 2 and 3. That is acceptable.
- UbxB:110 (Table I) right-aligns text columns (`---:`); use `---` for readable text cells.
- 1TGT:101–102, 104–105 and 122–123 break lines mid-sentence. This is harmless (soft breaks), but join the lines.

### Policy reminders (from standing rules)

- **"Numbers only in tables"**: every reply cites many numbers in prose, for example UbxB:21, aBh8:5–7, 1TGT:28 and GR:12–16. If the rule still applies, these sentences need a table reference instead of the number.
- **Past tense**: no future tense found. Every "would" is conditional (GR:5, GR:12, 24zd:58).
