# AUF mapper: live mechanism interventions

Status: all 30 live validation requests matched target-reference token IDs and finish reasons. Full evaluations released: jobs 31460, 31462–31468; collector 31469. SVD-1 and SVD-2 are running; remaining jobs are queued under the shared account GPU limit. No full-cohort speedup results yet.

## Question and scope

Which components of the final AUF fusion mapper retain its actual decoding benefit? This follow-up takes the useful frozen-checkpoint interventions from `interp.md` sections 1–5 and measures live request latency, speedup and acceptance. Math, KiCad and NanoCoder always use their respective adapted Qwen3-4B targets. Sections 6–7 are excluded. No reader or fitted-bias training is performed.

Section 1 is the shared mathematical definition, not a separate experiment. Fresh low-rank training and seed sweeps are omitted. Section 4's tokenwise target-shift restoration is omitted from live timing: it needs a second full model to construct base-target features; cached features would not provide a deployment measurement. Existing fixed-prefix restoration evidence is separate from this study.

## Frozen training provenance

Use the final individual rank-56 fusion AUF checkpoints from `dflash_auf_scale_20260910` (Math/KiCad `seen_16000`) and `dflash_nanocoder_sampled_auf_20260911` (NanoCoder `full/fusion_r56`). Each used 4,096 unique cached trajectories, response cap 4,096, eight sampled anchors per presentation, 2,000 updates, effective batch eight, and 16,000 example presentations. Only fusion factors were trained: 860,160 parameters, rank=alpha=56. This study does not train anything.

The inherited loss is weighted token CE through the first incorrect eligible proposal, inclusive. For proposal correctness indicators $a_j=\mathbf1[\arg\max q_j=y_j]$, valid mask $m_j$, and detached weight $w_j=\operatorname{stopgrad}(\prod_{i<j}(1-m_i+m_i a_i))$, the objective per microbatch is

$$\mathcal L_{\rm AUF}=-\frac{\sum_jm_jw_j\log q_j(y_j)}{\sum_jm_jw_j}.$$

The clean anchor is excluded, and at most 15 proposal labels follow it. Microbatch-normalized losses are equally averaged across accumulation/ranks, matching the inherited recipe. The target, drafter body, embeddings/head, and normalization remain frozen. Exact optimizer and checkpoint provenance are in the parent experiment reports; new preparation records checkpoint hashes and calibration IDs.

## Interventions

Let $h\in\mathbb R^{12800}$ concatenate the five selected target features, $u=F_0h$, and $W=BA\in\mathbb R^{2560\times12800}$. The full mapper supplies $N(u+Wh)$ to the frozen drafter. $N$ is its existing RMSNorm.

| Intervention | Correction before RMSNorm |
|---|---|
| SVD-1, SVD-2, SVD-4 | $W_kh$, retaining the leading $k$ singular directions of $W$ |
| Delete SVD-2 | $(W-W_2)h$ |
| Mean | $\mu=\mathbb E_{\rm training,response}[Wh]$ |
| Centered | $Wh-\mu$ |
| Radial mean | $u(u^\top\mu)/\max(u^\top u,10^{-20})$ |
| Tangent mean | $\mu-u(u^\top\mu)/\max(u^\top u,10^{-20})$ |

Mean calibration reuses the prior immutable training-only calibration: one trajectory from each of 128 training shards, response positions only. It is not a fitted bias or a mean over evaluation prompts. SVD uses FP64 thin QR of both factors followed by the small core SVD. Static matrix changes are folded into the BF16 fusion weight. Mean/centered offsets and dynamic projections are applied in FP32 to the native/folded BF16 fusion output, then cast back before the frozen RMSNorm. The radial/tangent runtime cost is included. These probes do not remove RMSNorm or prove that normalization causes the benefit.

## Evaluation and reporting

Same 128 heldout prompts per domain, unchanged chat templates and active target adapters, greedy nonthinking vLLM 0.28.0 on L40S. Response caps: Math 2,048, KiCad 8,192, NanoCoder 2,048; 15 speculative proposals. Reuse complete matched native and full-AUF controls from `dflash_auf_followup_20260911`. No new AR/native/full-AUF benchmark.

Every output token ID and finish reason must match the saved adapted-target AR reference. Engine initialization/warmup is separate from request latency; first-use JIT is monitored by the existing benchmark. Report summed request latency, tokens/s, speedup versus native and full AUF, paired-prompt bootstrap intervals, average accepted draft length and length including verifier bonus, position survival, inherited fitting time, and zero new fitting time. Dynamic projection overhead remains inside the measured request.

Results will be collected in `experiments/dflash_auf_live_probes_20260911/results/summary.json` and `results/report.md`. Validation artifacts are under that family's `validation/`; they are not scientific results. No speedup is inferred from CE or matrix energy.

## Execution across nodes

Mean, centered, radial and tangent jobs (31465–31468) are assigned to node12; SVD jobs remain on node06. Both nodes advertise L40S/Intel and use vLLM0.28.0+cu129, PyTorch2.13.0+cu129. The node12 transfer copied only required runtime code, benchmark inputs, two missing target adapters, centered exports and constant vectors (4.117GB); existing base models were reused. File hashes and runtime algebra were checked. Each migrated job checks short/long target-reference agreement on its variant before full evaluation in each domain. Node12 publishes completed measurement files to the shared spec_decode project, and the node06 collector reads them there. Temporary transfer copies were removed. No rollout or hidden-feature caches were copied.

## Added section 4 and section 5 follow-ups

User expanded scope: evaluate the existing AUF correction perpendicular to the tokenwise target shift; no retraining. Section4 is therefore no longer omitted from the planned follow-up. The diagnostic uses $t=F_0(h^L-h^0)$ and $c_\perp=c-t(c^\top t)/\max(t^\top t,10^{-20})$. The adapted target remains verifier. The auxiliary unadapted Qwen3-4B executes live with separate paged KV; its execution and the projection are inside request timings. This is a causal intervention with additional inference cost, not evidence of equal-cost deployment. The teacher/proposer integration is custom, reusing the existing validated vLLM teacher backend; a new integration gate must pass before full use. Teacher-LoRA contamination checks and exact target token/finish checks are mandatory. Teacher graph captures are counted alongside JIT events so cold capture requests are retimed. Full perpendicular jobs remain held until the integration gate has been audited.

Section5 adds the exact epsilon/gain-aware Jacobian $J_N(u)b=g/r\odot[b-u(u^\top b)/(d r^2)]$ and compares it with the finite normalized change $N(u+b)-N(u)$, using the AUF training mean for $b$. Measure prompt/response segments separately, prefix-median and global relative approximation error, radial energy fractions and sign crossings on the same 32 heldout cached prefixes/domain used previously. Numerical derivative tests cover generic, radial, tangent and zero-input cases in FP64. No response decoding or fitting is required for this geometry diagnostic. Live mean/radial/tangent timing remains the already queued evaluation, not an estimate from Jacobian error.

Code: `rms_geometry.py`, `teacher_backend.py`, `perpendicular_runtime.py`, `perpendicular_worker.py`, `perpendicular_engine.py`, `evaluate_perpendicular.py`, `validate_perpendicular.py`, `collect_perpendicular.py`. Results: `rms_geometry_{domain}.json` and `perpendicular_summary.json`. Additional training time is zero for both additions; inherited fit times are reported with speedup results.
