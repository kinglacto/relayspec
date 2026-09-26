# Temperature-1 domain pairing (prepared 2026-09-25, NOT launched)

This package adds sampled (T=1) versions of two greedy-only result sets:
- the in-domain columns of ICLR_v2 Table 2 (`tab:domain-main`);
- the P1 code pairing (`experiments/p1_code_pairing_20260925`).

It covers T1 (Qwen3-8B ← Qwen3-4B drafter), T2 (Qwen3-4B ← Qwen3-8B) and T4 (Llama3.1-8B ← Qwen3-4B,
text-level bridge). Nothing has been submitted. Both flags in `execution_policy.json` are `false`, and
`build_archive.py` refuses to pack a stage until its flag is set.

## Arms (per pair; every arm gets 1 bounded preflight + timing passes 0/1/2)

| Group | Arm tags | Fits | Cohort |
| --- | --- | --- | --- |
| (A) same domain | `P_codealpaca_ca2026092{2,3,4}` | CodeAlpaca fits, selection seeds 20260922/23/24 | CodeAlpaca publisher-test cohort (128) |
| (A) same domain | `P_chat_chat2026092{2,3,4}` | UltraFeedback-chat fits, same seeds | Chat cohort (128) |
| (B) paired code | `P_codealpaca_numina_{original,subset43,subset44}` | NuminaMath fits of Table 1 | CodeAlpaca test cohort |
| (B) paired code | `P_lcb_ca2026092{2,3,4}` | CodeAlpaca fits | Table-1 LiveCodeBench cohort (`…/workloads/{qwen,llama}/code_confirmation.json`) |
| native (new) | `P_codealpaca_native` (T1, T2, T4), `T4_chat_native` | – | no T=1 native exists on these cohorts |
| native (reused) | T1/T2/T4 LCB, T1/T2 Chat | – | Table 1 T=1 native passes; see below |

Arm counts: T1 13, T2 13, T4 14, for 40 arms, 40 preflights and 120 full runs.

Fit paths and node sha256 values are pinned in `make_jobs.py:FIT_SHA`. They were read-only checked on Turing,
and each equals the `checkpoint_sha` recorded by the greedy runs of the same fits. The nodes are fixed:
- T1 and T2 run on node08. The T1 NuminaMath subset43/44 fits exist only there.
- T4 runs on node09. Only node09 has the T4 fits, the Llama assets and the sampled-T4 runner files.

**No AR arms.** Table 1 reports T=1 only relative to the sampled native drafter ("No sampled AR run
exists"), and every ratio requested here is to native.

## Protocol = Table 1 T=1 column

`temp1_eval.py` is a thin wrapper in the style of `fresh_cohort_20260925/fresh_eval.py`. It calls the
unchanged runners:

| Arms | Runner |
| --- | --- |
| T1/T2 (all), T4 native | `paper_expansion_20260919/evaluate.py` |
| T4 mapped | `paper_expansion_20260919/validation/ops/evaluate_t4_sampled.py`, the runner behind Table 1's T4 T=1 rows |

The sampled-T4 runner exec's `evaluate.py` with its audited replacements and the retokenized point-mass
proposal bridge `t4_sampled_bridge.py`. See the 'Sampling' paragraph of `ICLR_v2/sections/expansion.tex`.

The wrapper rebinds only four names: `resolve_case` (the eval file is set from `cohort_selection.json`),
`HERE` (outputs and releases go to this folder), `execution_guard` and `source_hashes` (the wrapper hashes
are added). For the sampled-T4 runner, `HERE` also locates `validation/ops/*.py`. These are **symlinks** to
the paper_expansion files, so the loaded bridge and the recorded code hashes (`41204af2…`, `489a4eda…`) are
the Table-1 ones.

Decoding is therefore identical to Table 1 T=1:
- BF16/SDPA, temperature 1, top-p 1, top-k 0;
- `torch.manual_seed(0)` reset before every prompt, the same across fits and methods;
- 2,048-token cap;
- two 64-token warmups from the canonical warmup file;
- CUDA-synchronized timer around generation only;
- source E/H facade for mapped arms.

A local dry run stopped at contract creation confirmed the wiring for T1/T2 mapped and native, T4 native and
T4 sampled mapped:
- correct case and eval sha;
- `bridge_generator_sha` 489a4e… plus `sampled_bridge_contract` for T4 mapped;
- 1d636f… for T4 native.

Note that the greedy Table 2 in-domain numbers came from the matched-domain evaluator: seed 42, in-domain
warmups, the P1 CodeAlpaca copy. As requested, this package uses the Table-1 T=1 evaluator instead. The T=1
ratios therefore share Table 1's protocol, not the greedy Table-2 evaluator (greedy outputs do not depend on
the seed; sampled outputs do).

## Cohorts (`build_cohorts.py` → `data/`, provenance in `data/cohort_provenance.json`)

The canonical evaluator consumes stored `prompt_token_ids`. The frozen matched-domain cohorts
(`dflash_matched_domain_20260922/data/frozen/*_confirmation.json`) are re-serialised in the canonical row
schema, with the same order, ids and per-family token lists:

| File | Content |
| --- | --- |
| `codealpaca_qwen.json` | T1/T2 |
| `codealpaca_llama.json` | T4; Llama template date 22 Sep 2026 |
| `chat_llama_matched.json` | T4 |

Checks:
- Frozen token hashes are verified.
- CodeAlpaca ids equal the runtime `input_ids` of the greedy P1 runs for T1, T2 and T4 (128/128 each).
- The Qwen Chat token lists equal the Table-1 `qwen/chat_confirmation.json` exactly (128/128, in order), so
  T1/T2 Chat uses that canonical file.
- The Llama Chat rendering of the in-domain study differs from the Table-1 Llama Chat cohort in one token per
  prompt (the template date). T4 Chat therefore gets a new native arm.

## Reused native passes (`verify_reused_natives.py` → `reused_natives.json`)

A Table-1 T=1 native is reused only if all three saved passes have the contract a new native arm would have,
apart from the wrapper entries:
- same case and eval file sha;
- T=1 / top-p 1 / top-k 0 / seed 0 / cap 2048;
- `evaluate.py` and `common.py` hashes equal to the current files;
- same upstream, warmup and bridge hashes;
- key = digest;
- complete 128 rows;
- identical outputs across passes.

All five candidates pass. The only `code` differences are three non-executed helper scripts
(`monitor_e2.py`, `test_timing.py`, `timing_matrix.py`).

| Reference | Pass TPS | Jobs |
| --- | --- | --- |
| T1 LCB | 116.70 / 118.82 / 118.90 | 36101, 36105, 36105 |
| T1 Chat | 70.16 / 71.87 / 71.87 | 36101, 36105, 36199 |
| T2 LCB | 147.38 / 149.82 / 141.52 | 36127, 36199, 36199 |
| T2 Chat | 79.27 / 73.89 / 79.50 | 36127, 36199, 36199 |
| T4 LCB | 93.50 / 93.50 / 93.60 | 36102 ×3 |

These are exactly the Table-1 T=1 native references (for example, T1 LCB mean 118.14).

`python3 make_jobs.py --rerun-reused-natives` re-measures them in the same session instead. It adds 5 arms
and +4.3 GPU-h (see Uncertainties).

## Checks

`audit_preflights.py` runs on the bounded preflights, before any release. Output equality with native is
**not** required. The hard checks are:
- **Completeness and identity.**
  - 8 rows with the canonical length-stratified ids and caps 1/16/64×5/2048.
  - Key = digest(contract) = directory name; pass 0; no smoke or trace.
- **Contract.**
  - T=1, top-p 1, top-k 0, seed 0, cap 2048.
  - Case equal to Table-1 T=1 of the same pair and method except the eval file.
  - Eval sha equal to the local cohort, and checkpoint sha equal to the pinned node sha.
  - The following equal the Table-1 T=1 contract:
    - executed code hashes (including the T4 ops files);
    - upstream, warmup and bridge hashes and `sampled_bridge_contract`;
    - timer contract and library versions;
    - **every model_staging artifact hash**.
- **Rows.**
  - `input_ids` identical to the frozen cohort.
  - Output length ≤ cap, and equal to the cap when `finish_reason` is 'length'.
  - Positive seconds and ttft; acceptance lengths in 1..16.
- **Sampler consistency.** The first generated token comes from the target prefill after the seed reset, so it
  must equal native's first token on every prompt. This held 128/128 for every Table-1 T=1 fit, T4 included.
  A re-measured native must reproduce Table-1 outputs as prefixes.

Pass-0/1/2 releases are then staged per contract.

`audit_full.py` runs after the full runs. It checks:
- one result per pass whose key equals the released key;
- 128 rows in cohort order with identical `input_ids`;
- valid lengths and timings;
- **reproducibility**: identical `output_ids` and `acceptance_lengths` in passes 1 and 2 versus pass 0 (every
  existing Table-1 T=1 arm reproduces exactly, also across jobs);
- first-token equality with native on all 128 prompts;
- as information only, whether the preflight outputs are prefixes of the pass-0 outputs.

Waivers can be recorded in `reviewed_exceptions.json` after inspection. They apply to sampler-consistency and
reproducibility findings only.

The whole CPU pipeline was tested end to end on synthetic T1 results in a scratch copy (preflight audit → 39
releases → full archive → full audit → aggregate). The reused-native TPS values reproduce Table 1.

## Launch order (after the user authorizes; check `squeue -u yashas.kotre` and the 4-GPU share first)

Locally, in this folder:
```bash
# 1. set "evaluation_preflight_authorized": true in execution_policy.json
python3 build_archive.py --stage preflight
scp dist/temp1_domain_pairing_20260925.tar yashas.kotre@turing.iiit.ac.in:/home/yashas.kotre/spec_decode/
rsync -a jobs submit_preflight.sh submit_full.sh submit_preflight_T1.sh submit_full_T1.sh \
      submit_preflight_T2_T4.sh submit_full_T2_T4.sh yashas.kotre@turing.iiit.ac.in:/home/yashas.kotre/spec_decode/t1d_jobs/
```
On Turing:
```bash
bash /home/yashas.kotre/spec_decode/t1d_jobs/submit_preflight.sh     # 40 preflights, 2 lanes, T1 first (~1.0 h)
```
Locally, when they are done:
```bash
rsync -a yashas.kotre@turing.iiit.ac.in:/scratch/node08/yashas.kotre/spec_decode/experiments/temp1_domain_pairing_20260925/preflight_eval/ pf_raw/node08/
rsync -a yashas.kotre@turing.iiit.ac.in:/scratch/node09/yashas.kotre/spec_decode/experiments/temp1_domain_pairing_20260925/preflight_eval/ pf_raw/node09/
python3 audit_preflights.py pf_raw/node08 pf_raw/node09              # must print: ALL PASSED 120 releases staged
# set "evaluation_authorized": true
python3 build_archive.py --stage full
scp dist/temp1_domain_pairing_20260925.tar yashas.kotre@turing.iiit.ac.in:/home/yashas.kotre/spec_decode/
```
On Turing:
```bash
bash /home/yashas.kotre/spec_decode/t1d_jobs/submit_full.sh          # 120 runs, 2 lanes: all T1, then T2, then T4
```
Collect and aggregate:
```bash
rsync -a …node08…/temp1_domain_pairing_20260925/evaluations/ ev_raw/node08/
rsync -a …node09…/temp1_domain_pairing_20260925/evaluations/ ev_raw/node09/
python3 audit_full.py ev_raw/node08 ev_raw/node09 --preflight-dirs pf_raw/node08 pf_raw/node09
python3 aggregate.py ev_raw/node08 ev_raw/node09                   # prints the T=1 Table 2 and per-fit (P1-style) rows
```

**Staged alternative (T1 results about 0.6 h earlier):**
1. Run `submit_preflight_T1.sh`.
2. Run `audit_preflights.py --pairs T1 …`, then `build_archive.py --stage full`, then copy the tar.
3. Run `submit_full_T1.sh`.
4. Run `submit_preflight_T2_T4.sh` with `AFTER=<last job id of lane 0>:<last job id of lane 1>`.
5. Run `audit_preflights.py --pairs T2,T4 …`. Rebuild and recopy the tar: it is a superset. Copy it to a
   temporary name and `mv` it, so a job never extracts a half-written file.
6. Run `submit_full_T2_T4.sh` with `AFTER=` set as in step 4.

`AFTER=<id>[:<id>…]` delays the first job of every lane (afterany). Re-render with
`python3 make_jobs.py --lanes N [--pairs …] [--rerun-reused-natives]`. The `jobs/*_native_*` scripts for the
reused cohorts exist only for the `--rerun-reused-natives` variant; they are not in the default plan.

## Estimates (`estimate.py` → `estimates.json`; `make_jobs.py` → `schedule*.json`)

Timed generation is estimated as greedy request seconds of the same arm (P1 passes, matched-domain robustness
passes) × the Table-1 T=1/T=0 request-second ratio for the same pair, workload and method. The ratios are:

| Pair | Code, mapped | Code, native | Chat, mapped | Chat, native |
| --- | --- | --- | --- | --- |
| T1 | 1.35 | 1.45 | 1.20 | 1.26 |
| T2 | 1.45 | 1.33 | 1.23 | 1.33 |
| T4 | 1.72 | 1.90 | 1.62 | 1.76 |

Where the same prompts were already sampled, the measured T=1 seconds are used directly. Each job adds
+1.5 min of overhead; the P1 logs show about 0.75 min. Preflights are budgeted at 3 min.

Minutes per full run:

| Pair | CA native | CA in-domain | CA NuminaMath | Chat in-domain | Chat native | LCB code fit |
| --- | --- | --- | --- | --- | --- | --- |
| T1 | 8.6 | 8.5 | 10.0 | 22.3 | (reused) | 12.9 |
| T2 | 7.1 | 8.3 | 10.1 | 21.5 | (reused) | 11.9 |
| T4 | 11.2 | 13.8 | 20.4 | 24.2 | 17.8 | 13.5 |

| Scope | Full runs + preflights | GPU-h | Wall, 2 lanes |
| --- | --- | --- | --- |
| T1 | 39 + 13 | **9.1** (8.5 + 0.65) | preflight 0.35 h, full **4.3 h** |
| T2 | 39 + 13 | **8.8** (8.1 + 0.65) | – |
| T4 | 42 + 14 | **13.0** (12.3 + 0.7) | – |
| All pairs | 120 + 40 | **30.9** | preflight 1.0 h, full **14.5 h** (T1 done at 4.3 h, T2 at 8.4 h) |

- With `--rerun-reused-natives`: 35.2 GPU-h and 16.5 h full wall.
- With 3 lanes: 9.7 h; with 4 lanes: 7.3 h (only if the 4-GPU share is free).
- The upper bound at Slurm time limits (2 × estimate + 10 min, preflights 30 min) is 99.8 GPU-h.
- Record the GPU-hours in `turing_budget.json`.

## Uncertainties and blockers

1. **Not authorized.** Experiments were frozen on 2026-09-25. Both policy flags are `false`, and the launch
   needs the user's explicit go-ahead within the 4-GPU share.
2. **Deadline.** All pairs need about 16 h end to end on 2 lanes, which does not fit before Sep 26 17:29 IST
   unless the package is launched immediately. T1 alone needs about 5 h.
3. **Reused natives.** They were measured on Sep 20–21. The T1/T2 references ran on node09 (job 36105 and
   others), while T1/T2 mapped arms run on node08; Table 1 has the same construction. The T2 native passes are
   noisy: Chat 73.9–79.5 tok/s (pass SD 3.2) and LCB 141.5–149.8. A same-session re-measure costs +4.3 GPU-h
   (`--rerun-reused-natives`). The CodeAlpaca ratios use same-session, same-node natives.
4. **T4 Chat comparability.** The existing Table-1 T4 Chat NuminaMath-fit ratio (0.596) uses the earlier
   Llama template date; the new T4 in-domain Chat ratio uses the in-domain study's rendering. Each is measured
   against its own native.
5. **T4 sampled bridge.** Proposals are deterministic and retokenized, as in Table 1: the target's
   distribution is preserved, but this is not stochastic drafting. The fits were not retrained for sampling.
6. **Timing passes.** Outputs are identical across passes, so the three passes measure timing noise only.
   The spread across fits mixes fitting-data sensitivity with timing noise, as in Table 1.
7. **Estimate accuracy.** The T=1 output lengths are unknown, so run times may be off by about 20%. The time
   limits allow roughly 2×.
8. **Node-local assets.** Scratch is not durable. Re-check `FIT_SHA` and the model directories if
   submission is delayed; the preflight audit re-checks every artifact hash against Table 1.

## Files

| File | Role |
| --- | --- |
| `temp1_eval.py` | evaluator wrapper |
| `validation/ops/*.py` | symlinks to the Table-1 sampled-T4 runner and bridge |
| `cohort_selection.json`, `build_cohorts.py`, `data/` | cohorts |
| `verify_reused_natives.py`, `reused_natives.json` | native reuse |
| `estimate.py`, `estimates.json` | estimates |
| `make_jobs.py`, `plan.json`, `schedule*.json`, `jobs/`, `submit_{preflight,full}[_T1\|_T2_T4].sh` | rendering |
| `execution_policy.json` | flags `false` |
| `build_archive.py` | archive builder |
| `audit_preflights.py`, `audit_full.py` | audits |
| `aggregate.py` | summary: `summary.json` and printed tables |
