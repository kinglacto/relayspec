RelaySpec rebuttal: what each reviewer is asking (status as of 7 Nov, 11:45 IST)

Scores: UbxB 3, 1TGT 3, aBh8 2 (the one to flip), 24zd 3. Deadline about 18 Nov.


UBXB (3)

W1/Q1. Is the gain from the maps, or just from optimisation?
  Ask: F_i W_i can express the same matrices as editing F_i directly. Maybe the direct update only lost in Table 21
  because its learning rate wasn't tuned. Report a tuned comparison and the rank/conditioning of F_i.
  Answer: F_i is full rank but badly conditioned (condition number 1e4 to 1e6). So the maps act as a fixed,
  drafter-aware preconditioner, and that is the mechanism, not a confound. L1 tunes the learning rate separately for
  maps, the direct update and drafter LoRA.
  Status: the F_i analysis (A1) is done. L1 is running.

W2/Q2. Was transfer tested on prompts you never used?
  Ask: fresh prompts for code and one more transfer direction, recipe fixed in advance. Which choices used the test
  prompts?
  Answer: new fresh cohorts with unchanged checkpoints (E2a). 7 of 8 cells match or beat the paper: T1 code 0.963,
  T4 math 0.971, etc. The reverse direction was refit with the frozen recipe (E2b): 0.929 / 0.912. The provenance
  list (D1): the core design was chosen on a separate NuminaMath reserve.
  Status: done.


1TGT (3, low confidence, friendly)

W1. When is matching features enough, and when do you need the new target's outputs?
  Answer: it is enough when the old and new models predict similar tokens. Context error predicts speed
  (r = -0.91). LoRA targets change their outputs, which is why we use AUF there. E5 tests adding output supervision
  to reconstruction.
  Status: ready, waits for the T1 data capture.

W2. Why match each stream, if the drafter only sees the fused result?
  Answer: matching only the fused result is underdetermined, and the per-stream terms pin the maps down. That is
  mainly stability, plus slightly better transfer (1.025 vs 1.015). E6 runs per-stream only, fused only and both.
  Status: ready, waits for the T1 data capture.

W3. How do you choose which drafter to start from?
  Answer: same family is the default. A short fit's loss already ranks the pairs correctly. E7 tests this with two
  source drafters on one target.
  Status: being prepared.

Q1. Does mixed-domain data fix Qwen to Llama?
  Answer: E3 fits Qwen to Llama on mixed math+code+chat and evaluates on all workloads plus Spec-Bench.
  Status: fit done, evaluations queued.


ABH8 (2, weak reject)

W1. The real baseline is a drafter LoRA, and it nearly ties (1.418 vs 1.445), so a frozen drafter buys little.
  Answer (no conceding): show where they differ, with everything tuned.
  - L1: tuned head-to-head.
  - L2: equal parameter count.
  - L3: maps plus LoRA together.
  - L4: very little data.
  - L5: damage on other tasks.
  - L6: a different-width target (LoRA can't read it at all).
  - L7: EAGLE-3.
  - L8: more targets.
  - L9: serving cost.
  - Also move the comparison into the main text.
  Status: L1-L3 running; L4/L5 start after L1; L6/L7 ready; L8/L9 being prepared.

W2. Is the gain mostly KiCad? Does it only work on some tasks?
  Answer: τ goes up on every target. The gain follows headroom. KiCad is far from what the drafter knows. On
  NanoCoder the drafter is already good at code, so there is little left to gain. On EAGLE-3, NanoCoder gets 1.47x.
  E9 adds two new LoRA targets picked by a fixed rule, plus a headroom prediction made before fitting.
  Status: being prepared.

Q1. Were the Table 6 baselines trained with the same loss?
  Answer: SD2 (frozen) with AUF gives 1.249, the same as with its own loss (1.251); RelaySpec gets 1.406. E4
  retrains OmniDraft and SD2 with AUF.
  Status: BLOCKED. Needs Mukund's ~/sd2_baseline.


24ZD (3)

W1a/Q1. Was the direct projection baseline tuned on its own?
  Same as UbxB W1: A1 is done, L1 is running.

W1b/Q2. Table 22 changes whole recipes, not just the loss.
  Answer: a table of exactly what differs (D2, done). E10 changes only the loss, with data, init and schedule held
  fixed.
  Status: D2 done. E10 ready, waits for the T1 data capture.

W2/Q3. Transfer validation is narrow, and Llama chat is only 66.5%.
  Answer: fresh prompts for the reverse direction and for cross-family are done (E2a, E2b), plus the provenance
  list (D1). The fresh Llama chat number is skewed because the native Llama drafter was trained on UltraChat. E3
  (mixed data) targets the chat gap.
  Status: fresh prompts done. E3 evaluations queued.


WAITING ON YOU
  - Mukund's folder for E4.
  - Approval for Phase 2 (E5 on Qwen to Llama).

GPU used for the rebuttal so far: about 36 of 200 GPU-h.
