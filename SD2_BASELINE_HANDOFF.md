# SD² baseline for RelaySpec — handoff

**Status (as of 2026-11-07):** Finished. Every number below was recomputed from the raw result JSONs in `sd2_baseline/results/`. The runs took place 18–26 Sept 2026 on Turing (account `mukund.hebbar`, node07). There are two open issues; see §7.

**In brief:** On the three Qwen3-4B LoRA targets, RelaySpec beats every SD² variant. That includes SD²'s own main method, which fine-tunes the whole 627M-parameter drafter. RelaySpec reaches a harmonic mean of **1.406×** over the unadapted drafter. SD² with the drafter fine-tuned reaches **1.332×**, and SD² with the drafter frozen reaches **1.25×** under either loss. RelaySpec trains only 32.8M parameters.

---

## 1. What this is and why it exists

SD² (Berdoz, Rheinboldt & Wattenhofer, *Steering pretrained drafters during speculative decoding*, AAAI 2026, arXiv:2511.09844) is the closest method-level comparison to RelaySpec. Both condition an existing drafter on target hidden states. They differ in two ways:

| | RelaySpec | SD² |
|---|---|---|
| Where the adaptation sits | Linear map per target feature stream, **before** DFlash's fusion projection | Steering vector added as a bias **inside every drafter MLP** |
| What is trained | 5 maps only (32.8M) | Steering only (44.6M), or steering plus the full drafter (626.6M), which is SD²'s main method |

The paper PDF (`RelaySpec__Reusing_Frozen_DraftersAcross_Language_Model_Sizes.pdf`) cites only SD²'s self-reported numbers (Table 2, App. E). This baseline replaces that literature comparison with a controlled one on the same drafter, targets, data, and evaluation.

**Scope:** DFlash only, LoRA-fine-tuned targets only. The targets are Qwen3-4B with the GSM8K, KiCad and NanoCoder adapters. Cross-model transfer was deliberately **not** run. SD²'s drafter consumes no target features, so it has no prescription for a change in feature width. Any port would be our own construction, not the published method. The design rationale is in `2026-09-18-sd2-baseline-setting-a-config.md`.

---

## 2. Where everything lives (Turing)

Everything is under one directory on Turing:

```
/home/mukund.hebbar/sd2_baseline/
```

**Access:** this directory is read-only for the `ug2k24_cse` group, which includes `yashas.kotre`. The home directory allows traversal but not listing, so `ls /home/mukund.hebbar` fails; use the full paths below. **Don't run anything in place.** The scripts write to `ROOT / "modules"`, `ROOT / "results"` and `/tmp/mukund.hebbar/…`. Copy what you need into your own home first:

```bash
rsync -a --exclude .venv --exclude __pycache__ /home/mukund.hebbar/sd2_baseline/ ~/sd2_baseline/
# then fix hard-coded paths: ROOT = Path.home()/"sd2_baseline" already follows $HOME,
# but grep for "/tmp/mukund.hebbar" (build.py, train_auf.py, eval_speedup.py, extract_features.py)
```

### Required files

All paths are relative to `/home/mukund.hebbar/sd2_baseline/`.

| What | Path | Size |
|---|---|---:|
| **SD² mechanism** | `steering.py` | 11 KB |
| Model and method builder | `build.py` | 10 KB |
| Losses | `objectives_auf.py`, `objectives_kl.py` | |
| SD² training (AUF / KL / `--train-drafter`) | `train_auf.py` | |
| RelaySpec comparison arm | `relayspec.py`, `train_relayspec.py`, `eval_relayspec.py` | |
| Evaluation harness | `eval_speedup.py` | |
| Data pipeline | `prepare_splits.py`, `generate_vllm.py`, `extract_features.py` | |
| Launchers | `launch_full_grid.sh`, `launch_eval_grid.sh`, `launch_sensitivity.sh` | |
| DFlash / SpecForge (vendored, `specforge 0.2.0`) | `SpecForge/` | 11 MB |
| DFlash Qwen3-4B drafter | `model_staging/dflash_qwen3_4b/draft/` | 1.1 GB |
| Qwen3-4B target | `model_staging/dflash_qwen3_4b/target/` | 7.5 GB |
| LoRA adapters (each has `source_info.json`) | `model_staging/adapters/{gsm8k,kicad,nanocoder}/` | 891 MB |
| Train/eval splits + manifest (hashes, sources) | `data/splits/` (`manifest.json`) | |
| Target responses (train 4,096 / eval 128 per domain) | `data/responses/{domain}_{train,eval}.json` | |
| **Result JSONs** (every number in §5) | `results/` | 2.6 MB |
| Fit summaries (params, time, memory, loss) | `modules*/{domain}/seed*/summary.json` | |
| Logs: training, eval, LR screen | `logs_train_{auf,kl,rs}_*.log`, `logs_eval_*`, `logs_lrscreen_kl_*.log`, `logs_full/` (SD²-full), `logs_eda/` (leak-check scripts) | |
| Python env (torch 2.13.0+cu129, transformers 5.16.1, peft 0.20.0) | `.venv/` (build your own; a venv's paths assume its own location) | 6.2 GB |

### Checkpoints that still exist

| Arm | Path | Size |
|---|---|---:|
| SD² + AUF, frozen drafter | `modules/{gsm8k,kicad,nanocoder}/seed{42,43,44}/steering.pt` | ~178 MB each |
| RelaySpec + AUF | `modules_relayspec/{gsm8k,kicad,nanocoder}/seed{42,43,44}/maps.pt` | ~131 MB each |
| EDA / OmniDraft (context only) | `modules_eda/`, `modules_omnidraft/` | small |

### Lost: regenerate if needed

These were on node07 node-local scratch, which expires after 15 days:

| What | Former path (node07) |
|---|---|
| 5-tap feature cache | `/tmp/mukund.hebbar/sd2_features/` |
| Target last-hidden cache (needed for KL) | `/tmp/mukund.hebbar/sd2_target_hidden/` |
| SD² + KL frozen checkpoints | `modules/*/seed*_kl/` (not present on home) |
| SD²-full checkpoints (`drafter.pt` + `steering.pt`) | `/tmp/mukund.hebbar/sd2_full_ckpts/` |
| Qwen3-8B stretch files (invalid anyway, §6) | `/tmp/mukund.hebbar/sd2_8b/` |

### Related docs

These are in the `relayspec` project repo, not on Turing:

| What | File |
|---|---|
| Design spec | `2026-09-18-sd2-baseline-setting-a-config.md` |
| Earlier results write-up (also has unrelated 4B→32B work) | `2026-09-24-benchmark-results-compiled.md` |
| EDA / OmniDraft baselines (same harness) | `2026-09-25-eda-baseline-setting-a-config.md`, `2026-09-26-omnidraft-baseline-setting-a.md` |
| Cluster rules (Slurm only, GPU budget ledger, GPU caps) | `usage_guide.md`, `turing_guide.md` |

A local snapshot of the code, logs, results and data (no weights or checkpoints) is also in `relayspec/sd2_baseline/`.

### File map (`sd2_baseline/`)

| File | Role |
|---|---|
| `steering.py` | **SD² mechanism**: `SteeringModule`, the patched MLP, and the patched DFlash forward paths |
| `build.py` | Builds the frozen DFlash drafter, its wrapper and the target head, then installs one method: `sd2`, `relayspec`, `eda` or `omnidraft`. Selects the objective. |
| `objectives_auf.py` | Accept-until-fail loss, identical to RelaySpec's (paper Eq. 3) |
| `objectives_kl.py` | SD²'s native dense forward KL to the target. Also reverse KL, used for OmniDraft. |
| `train_auf.py` | Trains SD² (`--objective auf\|kl`, `--train-drafter` for SD²-full) |
| `train_relayspec.py`, `relayspec.py` | RelaySpec comparison arm on the same harness |
| `eval_speedup.py` / `eval_relayspec.py` | Single-request speed evaluation: autoregressive (AR) vs unadapted vs adapted drafter |
| `prepare_splits.py` → `generate_vllm.py` → `extract_features.py` | Data pipeline: splits → target responses → 5-tap and target-hidden feature caches |
| `launch_full_grid.sh`, `launch_eval_grid.sh`, `launch_sensitivity.sh` | Slurm launchers (node07) |
| `results/*.json` | One file per (method, domain, seed). See §5.4 for the naming scheme. |
| `modules*/…/summary.json` | Per-fit summaries: params, steps, seconds, peak memory, loss history |
| `logs_*` | Training, evaluation, generation and feature-extraction logs, plus the learning-rate screen |
| `SpecForge/` | Vendored SpecForge, which provides DFlash (`DFlashDraftModel`, `OnlineDFlashModel`) |
| `eval_v2.py`, `launch_v2.sh`, `verify_full.py`, `diag_*`, `*8b*` | Unused or diagnostic. **No reported number comes from these.** |

---

## 3. The mechanism, ported to DFlash

The steering vector is computed once per block, at the anchor position, from three of DFlash's five existing target taps:

$$g_t = \mathrm{LayerNorm}\big(W_{hml}[h_t; m_t; l_t]\big),\quad W_{hml}\in\mathbb{R}^{2560\times 7680}$$

It is injected as a bias shared across all drafter layers, added to each MLP up-projection before gating (SD² Eq. 2):

$$\mathrm{MLP}(a) = W_d\big((W_u a + W_s g_t)\odot \sigma(W_g a)\big),\quad W_s\in\mathbb{R}^{9728\times 2560}$$

Porting decisions:
- **Anchor equals SD²'s "first rejected token" position.** DFlash's anchor is the last committed token, which is the same position, so no translation is needed.
- **Taps:** DFlash taps Qwen3-4B layers `[1, 9, 17, 25, 33]`. SD² uses taps 1, 17 and 33 (indices 0/2/4), which nearly matches SD²'s own `{3, L/2, L−2}` rule and costs no extra target compute.
- **No random offset δ.** SD² needs δ because its drafter is autoregressive. DFlash predicts all 15 positions in one pass, so every position already gets gradient.
- **Initialization:** `W_hml = [I I I]` and `W_s = 0`, so the drafter is exactly unchanged before training. RelaySpec's identity-initialized maps have the same property.
- **Parameters:** 19.66M (`W_hml`) + 24.90M (`W_s`) + LayerNorm = **44.57M**. RelaySpec uses 32.77M.

### Core code (`steering.py`, trimmed)

```python
PRIMARY_TAP_INDICES = (0, 2, 4)   # taps 1/17/33 within DFlash's 5-tap (5x2560) context
DR = 2560

class SteeringModule(nn.Module):
    """g_t = LayerNorm(W_hml [h, m, l]);  bias = Ws @ g_t."""
    def __init__(self, dr=DR, ffn_dim=9728, tap_indices=PRIMARY_TAP_INDICES):
        super().__init__()
        self.dr, self.tap_indices = dr, tap_indices
        self.w_hml = nn.Linear(3 * dr, dr, bias=False)
        self.norm  = nn.LayerNorm(dr)
        self.w_s   = nn.Linear(dr, ffn_dim, bias=False)
        with torch.no_grad():
            eye = torch.eye(dr)
            self.w_hml.weight.copy_(torch.cat([eye, eye, eye], dim=1))  # g_t = h+m+l at init
            self.w_s.weight.zero_()                                      # exact no-op at init

    def steering_bias(self, target_hidden, anchor_positions):
        # target_hidden: (bsz, seq, 5*dr) pre-fusion context; anchor_positions: (bsz, n_blocks)
        idx = anchor_positions.unsqueeze(-1).expand(-1, -1, target_hidden.shape[-1])
        ctx = torch.gather(target_hidden, 1, idx)
        i, j, k = self.tap_indices; dr = self.dr
        hml = torch.cat([ctx[..., i*dr:(i+1)*dr], ctx[..., j*dr:(j+1)*dr], ctx[..., k*dr:(k+1)*dr]], -1)
        return self.w_s(self.norm(self.w_hml(hml.to(self.w_hml.weight.dtype))))  # (bsz, n_blocks, ffn)


def _patched_mlp_forward(self, x):            # replaces Qwen3MLP.forward in every drafter layer
    bias = getattr(self, "_sd2_bias", None)
    up = self.up_proj(x)
    if bias is not None:
        up = up + bias.to(up.dtype)           # inject before the SiLU gate (SD^2 Eq. 2)
    return self.down_proj(self.act_fn(self.gate_proj(x)) * up)
```

Inside the patched `DFlashDraftModel.forward`:
- **Training:** the patched `OnlineDFlashModel._forward_draft_blocks` passes the sampled `anchor_positions` through. The per-block bias is broadcast over the block's 16 positions and masked by `block_keep_mask`.
- **Inference** (`spec_generate`): the anchor is the last position of the running context (`target_hidden.shape[1] - 1`). One bias is used for the whole block.
- The bias is set as `layer.mlp._sd2_bias` on every layer before the decoder loop and cleared afterwards.
- Everything is monkeypatched through `install_sd2_steering(draft, wrapper, ffn_dim, dr)`. **Upstream SpecForge is not edited.**

### Objectives

**AUF** (`objectives_auf.py`) is the same loss as RelaySpec's own maps use, so it isolates *placement* from *loss*. It is a hard-label cross-entropy over the correct prefix plus the first wrong proposal, with a stop-gradient support mask:

```python
with torch.no_grad():
    valid   = weight_mask > 0
    correct = (logits.argmax(-1) == target_ids) | ~valid
    before  = torch.cat([torch.ones_like(correct[..., :1]), correct[..., :-1]], -1)
    support = before.long().cumprod(-1).to(weight_mask.dtype)   # keep first failure, drop later
loss = (neg_log_q * weight_mask * support).sum() / (weight_mask * support).sum()
```

**KL** (`objectives_kl.py`) is SD²'s native loss: dense forward KL D(π_target ‖ π_drafter) over **every** valid response position, with no first-failure truncation. π_target is recovered exactly by applying the (frozen) LM head to the cached target last-layer hidden state, so no logits cache is needed:

```python
log_q = F.log_softmax(drafter_logits.float(), -1)                 # gradient flows here
with torch.no_grad():
    log_p = F.log_softmax(lm_head(aligned_target_hidden).float(), -1)
kl  = (log_p.exp() * (log_p - log_q)).sum(-1)
loss = (kl * weight_mask).sum() / weight_mask.sum()               # dense, no support mask
```

---

## 4. Protocol

### Data
- **Training:** 4,096 target-generated responses per domain (vLLM, 4,096-token response cap). These are fresh draws, disjoint by `group_id`/hash from earlier splits.
- **Evaluation:** 128 held-out prompts per domain.
- **Prompt formats** (these were fixed on 20–21 Sept after a bug; see `data/splits/manifest.json`):
  - GSM8K uses the GRPO-style wrapped instruction.
  - NanoCoder includes its system prompt.
  - KiCad folds the system content into the user turn.
- **Overlap check:** zero exact overlap between train and eval prompts for all three domains.

### Fitting recipe

The same recipe was used for every frozen-drafter arm, matching RelaySpec App. A.2:

| Setting | Value |
|---|---|
| Optimizer | AdamW: weight decay 0, β = (0.9, 0.999), ε = 1e-8 |
| Schedule | 5% warmup, then cosine decay |
| Length | 1 epoch = 512 steps |
| Batch | Global batch 8 (2 per GPU × 2 GPUs × 2 accumulation steps), DDP |
| Anchors | ≤ 32 per response |
| Precision | FP32 trainables, BF16 autocast forward |
| Seeds | 42, 43, 44 |

| Arm | Trained | LR | Grad clip |
|---|---|---|---|
| RelaySpec + AUF | 5 maps (32.77M) | 1e-4 (fixed) | 1.0 |
| SD² + AUF, frozen drafter | steering (44.57M) | 1e-4 | 1.0 |
| SD² + KL, frozen drafter | steering (44.57M) | **3e-4** (screened over {3e-5, 1e-4, 3e-4} on GSM8K, seed 999, by held-out loss) | 1.0 |
| SD² + KL, drafter fine-tuned (SD²'s main method) | steering + drafter body (626.57M), one AdamW group | **2e-5** (SD² paper value, not re-screened) | **0.5** (SD² paper value) |

The 512-step budget was confirmed sufficient for SD²-full. In a 2-seed GSM8K pilot with validation every 32 steps, validation loss fell from 1.97 to 1.61 over the first ~160 steps, then stayed flat.

### Evaluation (`eval_speedup.py`)
- **Inference setup:** BF16 Transformers with SDPA attention, greedy decoding (temperature 0), one serial request per L40S, DFlash block size 16, Qwen thinking off.
- **Response cap: 2,048 tokens for all three domains, including KiCad.** The paper's KiCad headline uses 8,192.
- **Metrics:**
  - Speedup: the mean per-request tokens/s divided by the unadapted drafter's.
  - τ: pooled emitted tokens per verification step, including the target's correction or bonus token.
  - HM: harmonic mean of the speedups across the three domains.
- The AR and unadapted measurements are seed-independent and cached per domain. The unadapted τ is identical to three decimals across seeds.

### Commands (run from `~/sd2_baseline` with `PYTHONPATH=SpecForge:.` and `.venv` active)

```bash
# Data (already done; inputs in data/)
python3 prepare_splits.py --domains gsm8k nanocoder kicad
python3 generate_vllm.py   --domain gsm8k --split train --worker 0 --workers 4
python3 extract_features.py --domain gsm8k --split train --worker 0 --workers 4   # + --target-hidden-only for KL cache

# Fit (2 GPUs)
torchrun --nproc_per_node=2 train_auf.py --domain gsm8k --objective auf --seed 42 --lr 1e-4
torchrun --nproc_per_node=2 train_auf.py --domain gsm8k --objective kl  --seed 42 --lr 3e-4
torchrun --nproc_per_node=2 train_auf.py --domain gsm8k --objective kl  --seed 42 --lr 2e-5 --grad-clip 0.5 --train-drafter
torchrun --nproc_per_node=2 train_relayspec.py --domain gsm8k --seed 42 --lr 1e-4

# Evaluate (1 GPU)
python3 eval_speedup.py   --domain gsm8k --objective auf --seed 42
python3 eval_speedup.py   --domain gsm8k --objective kl  --seed 42 [--full]
python3 eval_relayspec.py --domain gsm8k --seed 42
```

The full launchers are `launch_full_grid.sh` and `launch_eval_grid.sh`. They use `srun -p u22 -A priyesh.shukla --qos=high -w node07`. Follow the budget and node rules in `usage_guide.md` before reusing them.

Output paths:
- Checkpoints go to `modules/{domain}/seed{N}[_kl]/steering.pt`.
- SD²-full checkpoints go to `/tmp/mukund.hebbar/sd2_full_ckpts/…`, as `drafter.pt` plus `steering.pt`.
- Results go to `results/[{method}_]{domain}_seed{N}[_kl][_full]_eval.json`.

---

## 5. Results

### 5.1 Main table: speedup over the unadapted drafter (mean ± SD over 3 seeds; τ in parentheses)

| Method | Trainable params | GSM8K | KiCad | NanoCoder | **HM** |
|---|---:|---|---|---|---:|
| **RelaySpec (5 maps), AUF** | 32.8M | **1.339 ± .012** (6.45) | **2.124 ± .042** (10.80) | **1.092 ± .009** (5.43) | **1.406** |
| SD² + drafter fine-tuned, KL | 626.6M | 1.293 ± .018 (6.29) | 1.927 ± .029 (10.00) | 1.041 ± .029 (5.29) | 1.332 |
| SD², frozen drafter, AUF | 44.6M | 1.292 ± .014 (6.18) | 1.481 ± .007 (7.81) | 1.050 ± .007 (5.34) | 1.249 |
| SD², frozen drafter, KL | 44.6M | 1.218 ± .018 (5.97) | 1.758 ± .046 (8.87) | 0.991 ± .027 (5.11) | 1.251 |

### 5.2 Absolute throughput (tokens/s, 3-seed mean)

| Domain | AR | Unadapted | SD² + AUF | SD² + KL | SD²-full + KL | RelaySpec |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K | 39.2 | 134.5 (3.43× AR) | 173.7 | 163.8 | 173.4 | 180.0 (4.60× AR) |
| KiCad | 39.9 | 152.1 (3.85× AR) | 225.2 | 267.2 | 292.9 | 322.8 (8.18× AR) |
| NanoCoder | 39.2 | 155.1 (3.92× AR) | 163.0 | 153.7 | 161.5 | 169.4 (4.33× AR) |

### 5.3 Per-seed speedup over unadapted (seeds 42 / 43 / 44)

| Arm | GSM8K | KiCad | NanoCoder |
|---|---|---|---|
| RelaySpec + AUF | 1.346 / 1.345 / 1.325 | 2.131 / 2.079 / 2.161 | 1.082 / 1.096 / 1.099 |
| SD² + AUF (frozen) | 1.286 / 1.308 / 1.282 | 1.474 / 1.488 / 1.482 | 1.043 / 1.054 / 1.054 |
| SD² + KL (frozen) | 1.213 / 1.203 / 1.238 | 1.713 / 1.755 / 1.806 | 0.960 / 1.001 / 1.011 |
| SD² + KL (full) | 1.272 / 1.303 / 1.304 | 1.947 / 1.894 / 1.940 | 1.071 / 1.039 / 1.013 |

### 5.4 Fitting cost (2 × L40S, mean per seed, 512 steps)

| Arm | GSM8K | KiCad | NanoCoder | Peak memory per GPU |
|---|---:|---:|---:|---:|
| RelaySpec + AUF | 171 s | 564 s | 180 s | ~3.4–4.9 GB |
| SD² + AUF (frozen) | 176 s | 577 s | 181 s | ~3.6–4.4 GB |
| SD² + KL (frozen) | 275 s | 734 s | 289 s | ~3.7–4.5 GB |
| SD² + KL (full) | 360 s | 831 s | 366 s | ~14.5–16.1 GB |

The 27 frozen-drafter fits total about 1.5 GPU-hours. The 9 SD²-full fits add about 3.6 GPU-hours. One SD²-full checkpoint is ~1.34 GB (bf16 drafter plus fp32 steering), against ~178 MB for steering only.

### 5.5 How to read the results
- **Placement, with the loss held fixed (AUF vs AUF):** RelaySpec's maps beat SD²'s MLP steering on every domain (HM 1.406 vs 1.249). The gap is largest on KiCad (2.12× vs 1.48×). This is the cell that supports RelaySpec's placement claim.
- **Unfreezing the drafter helps SD² but does not catch up.** SD²-full improves on frozen SD² + KL in every domain, but still trails RelaySpec while training ~19× more parameters.
- **Frozen SD²'s best loss depends on the domain.** KL wins on KiCad and AUF wins on GSM8K and NanoCoder. The two HMs are effectively tied (1.249 vs 1.251).
- **Checkpoint checks on SD²-full:**
  - 42–45 of the 58 drafter tensors moved (median relative change 0.3–0.7%).
  - ‖W_s‖ is about 10× smaller than in the frozen arm (1.7–2.2 vs 18.6–20.1), so most of the adaptation moves into the drafter weights.
- **Agreement with the paper's Table 1 (RelaySpec rows):**
  - Speedup over the unadapted drafter (×ref): GSM8K 1.34 vs the paper's 1.38, NanoCoder 1.09 vs 1.08.
  - KiCad ×ref is 2.12 vs the paper's 1.90 because of the different cap (2,048 vs 8,192 tokens). RelaySpec vs AR still matches closely (8.18× vs 8.06×).

### 5.6 Other baselines run on the same harness (context)

| Method | Params | GSM8K | KiCad | NanoCoder | HM |
|---|---:|---|---|---|---:|
| EDA (private FFN expert, AUF, LR 3e-3) | 147.5M | 1.323 | **2.399** | **1.107** | **1.445** |
| OmniDraft (drafter LoRA r = 32, reverse KL) | 9.2M | 1.314 | 1.393 | 1.031 | 1.225 |

EDA has a higher HM than RelaySpec. Its learning rate came from the same leaky screen (§7.1), and it adds +10% draft-step latency. The OmniDraft write-up records EDA as "dropped". See the EDA and OmniDraft docs for details.

---

## 6. Excluded data: do not cite
- **Qwen3-8B stretch targets** (`results/*gsm8k_8b*`, `*codealpaca_8b*`): training used wrapped prompts, but evaluation used bare prompts, and CodeAlpaca was also missing its system prompt. These runs were never corrected or re-run, so the files exist but are invalid.
- **Extra GSM8K seed-44 measurements:** this SD²-full checkpoint was measured three times (1.343×, 1.272×, 1.304×). The table uses the isolated, cache-free re-run (1.304×). The ±2.7% spread comes from BF16 near-tie token flips cascading under greedy decoding. Expect a similar few-percent noise in any single timing pass. τ is the more stable metric.
- **Missing AR numbers for KiCad SD² + AUF:** that cache predates AR caching, so speedup over AR is not recorded. The ratios against the unadapted drafter are valid.

## 7. Open issues
1. **Selection leak in the learning-rate screens.** The SD² + KL learning rate (3e-4) and EDA's (3e-3) were chosen by teacher-forced loss on features from the **same 128 eval prompts** used for throughput. RelaySpec is unaffected because its learning rate was fixed. *Fix:* redo the screen on 128 held-out training rows, then keep the final fits on all 4,096.
2. **KiCad near-duplicates.** 1 eval prompt has word-Jaccard ≥ 0.9 and 8 have ≥ 0.8 to a training prompt (same course assignments, mirrored boilerplate). This affects all methods. *Fix:* recompute KiCad ratios without these 8 prompts from the saved per-prompt rows (scripts: `logs_eda/leak_check.py`, `leak_kicad*.py`).
3. **Stop rule.** `eval_speedup.py` stops speculative decoding only at `<|im_end|>`, while the AR baseline also stops at `<|endoftext|>`. Re-running NanoCoder with both stop tokens gave byte-identical outputs, so the reported numbers stand. `eval_v2.py` has the corrected rule.
4. **Statistics.** There is one timing pass per seed. The planned 3 seeds × 3 passes with Welch's t-test (spec §6) was not done.
5. **Not run:** the RelaySpec + KL cell (which would complete a 2×2 of placement × loss), per-layer `W_s^{(l)}`, the literal SD² taps `{3, 18, 34}` sensitivity run, and SD² on EAGLE-3.

## 8. Reproducing from scratch

The feature caches and the KL/full checkpoints are gone (§2), so any re-run must regenerate them:

1. Copy the directory as in §2. Create a venv with torch 2.13.0+cu129, transformers 5.16.1, peft 0.20.0 and safetensors 0.8.0, then `pip install -e SpecForge`. For exact pins, run `/home/mukund.hebbar/sd2_baseline/.venv/bin/pip freeze`.
2. Model weights are in `model_staging/` (copied by the rsync in §2). To save home quota (50 GB), point `DOMAIN_CFG` in `build.py` and `ADAPTERS` in `eval_speedup.py` at a copy on node scratch instead.
3. Run `extract_features.py` for train and eval in each domain, twice: once for the 5-tap cache and once with `--target-hidden-only` for the KL cache. Responses are already in `data/responses/`. Replace `/tmp/mukund.hebbar/…` with your own scratch path in `build.py`, `train_auf.py`, `eval_speedup.py` and `extract_features.py`.
4. Fit, then evaluate, with the commands in §4. A full redo of every arm is about 5 GPU-hours of fitting plus evaluation. KiCad evaluation dominates: about 2 hours per seed if AR is not cached.
