# KiCad target screen and math fusion mechanism

Two separately interpreted follow-ups. No target or drafter training has been launched in this family.

## KiCad

`prepare.py` pins publisher code; `download.py` stages the ordinary rank-64 adapter and historical s-expression dataset locally. `prepare_data.py` reproduces the published `train_local.py` ordering, template (including tools/fallback), <=8192 full-sequence filter and 2% seed-42 split. A recovered split remains author validation, not an independent test; source overlap and uncertainty must be reported. The current 100k SKiDL dataset is not substituted.

`audit_validator.py` tests the unmodified publisher structural checker against a hand-audited divider, equivalent whitespace and malformed/reference-error cases. Its score and `is_valid` are heuristic diagnostics, not functional circuit accuracy. The author's score>.7 threshold accepts a .96-scoring unknown-reference error; no accuracy labels may be derived from that threshold.

`kicad_eval.py` uses the existing validated vLLM runtime with rank limit64, context16384 and completion cap8192, original system/user messages, thinking disabled, greedy BF16 inference. BF16, backend and decoding differ from the author's NF4 sampled evaluation; see `setup/kicad_contract.json`. Compare base and adapted targets separately against their own AR outputs. Four representative prompts precede any 128-prompt scaling. Preserve exact tokens, finish reason, timing, acceptance counts and per-position survival counts. Quality claims need a separate verified functional contract and defensible held-out data.

## Math mechanism

Reuse the trained math fusion-r56 update ΔF=BA. `math_moments.py` reads only the existing 4096-example training-feature cache and computes μ=E_train[BAh]. It accumulates rank-space first and second moments in FP64, without storing a dense feature covariance. Report prompt+response and response-only moments separately; the primary intervention uses all positions because the fusion consumes prefix context.

`mechanism_runtime.py` adds a fixed vector to the vLLM fusion output before the frozen RMSNorm. Four conditions are F0h+0 (original), F0h+μ (constant), (F0+BA)h−μ (centered), and (F0+BA)h+0 (full). All execute the same addition kernel, including zero controls. This is a post-training causal intervention, not a separately trained bias-only model. Full-source training cost is inherited. The constant is estimated from training data, never evaluation prompts.

`math_eval.py` uses the same 128 held-out math prompts, math target LoRA, greedy cap2048, safe isolated target/draft LoRA runtime and acceptance instrumentation as the completed workload study. `launch_math.py` submits four eight-prompt checks. Do not scale until exact AR token/finish equality and runtime intervention checks pass. Compare fresh four-way timings; older timing controls are not mixed into this intervention's speedups.

Scripts and contracts are local; model execution is under `/tmp/yashas.kotre/spec_decode` on authorized L40S nodes. CPU moments use node12; inference uses node06. Slurm reservations and recorded assistant jobs enforce a four-GPU aggregate cap. Preflight evidence stays in `validation/`, not experiment_logs. Final substantive reports follow after validation and completed measurements.
