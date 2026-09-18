# Rollout length increase study

Training cap: 4096 versus previous512; identical16384 training problems,256 dev, C-only mapper,32 feature positions. Evaluation:128 prompts,2048-token cap, thinking disabled, vLLM, ordinary EOS. Both native and both mapper checkpoints compared on the same GPU per prompt. Fresh AR4/AR8 controls; temperature0, top_p1, top_k disabled, seed0, BF16, block16, paper math prompt.

| Pipeline | Tokens/s | Mean output length | Truncated |
|---|---:|---:|---:|
| ar4 | 81.61 | 964.5 | 18.8% |
| native4 | 450.18 | 966.4 | 16.4% |
| ar8 | 46.04 | 974.1 | 18.0% |
| native8 | 246.98 | 996.7 | 17.2% |
| mapped512 | 257.27 | 952.6 | 15.6% |
| mapped4096 | 257.67 | 952.6 | 15.6% |

Ratios above1 favor the denominator pipeline:
- ar4_over_native4: wall 5.5049×,95% CI [5.166407928249736, 5.85378532627603]; token-normalized 5.5160×.
- ar8_over_native8: wall 5.2430×,95% CI [4.89447261109734, 5.590286894871188]; token-normalized 5.3645×.
- ar8_over_mapped512: wall 5.7143×,95% CI [5.316455553959333, 6.118337331339239]; token-normalized 5.5880×.
- ar8_over_mapped4096: wall 5.7233×,95% CI [5.326408414108988, 6.129907185918904]; token-normalized 5.5968×.
- old512_over_new4096: wall 1.0016×,95% CI [0.9979560349509015, 1.0051522312097538]; token-normalized 1.0016×.
- native_over_new4096: wall 1.0916×,95% CI [1.0436306932965864, 1.1441046248596058]; token-normalized 1.0433×.
- native_over_old512: wall 1.0899×,95% CI [1.0421204172979521, 1.1424283548901943]; token-normalized 1.0417×.

Run: /tmp/yashas.kotre/spec_decode/experiments/dflash_rollout_length_20260905
Jobs: 27613, 27614, 27616, 27617, 27620, 27629, 27630, 27661, 27662, 27679, 27682, 27683
Charged GPU-hours: 6.533333333333333

Pinned paper reference: https://arxiv.org/html/2602.06036v1 ; code revision b0375dfb6c9a8820088ade033861d649ce70c8a7. Backend/hardware/timing deviations are declared in evaluation2048/protocol.json. Source/config/hashes, validation, full rollouts, paired sparse features, raw evaluation outputs and telemetry are retained in this family. See summary.json for exact provenance and timing. New captured vectors persist for retraining; scratch retention is not a durable backup.

Limitations: 128 previously inspected eval problems; exploratory comparison; BF16 output disagreement, no task accuracy equivalence claim; 32 uniformly sampled positions span longer sequences; L40S/vLLM and timing differ from paper H200/Transformers; not exact replication; Decode-TPOT proxy uses vLLM timestamps; does not remove initial draft prefill exactly as paper code does; Intervals reflect prompt sampling, not training seed variance.
