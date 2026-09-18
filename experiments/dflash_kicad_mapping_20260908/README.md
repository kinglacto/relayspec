# Fixed KiCad-LoRA target: complete mapper experiment

Every target call uses `AbijahKaj/qwen3-4b-kicad-netlist` revision `ba1878e0777bf02c22bcef1c3e9b79095181d455` on the pinned Qwen3-4B. There is no unadapted-target condition.

Production path:

- `prepare_data.py`, `setup/{train,eval,contract}.json`: pinned source reconstruction;4096 unique training prompts and128 evaluation prompts, no exact prompt overlap.
- `runtime_r2.py`, `generate_spec.py`, `bootstrap.py`: vLLM native-DFlash accelerated LoRA-target rollouts at4096-token cap; checked first32 AR rollouts reused. All32 comparison outputs matched exactly.
- `capture.py`, `runtime.py`: replay through the active LoRA target; dense BF16 selected-layer features and source tokens persisted.
- `model.py`, `train.py`: canonical SpecForge token CE, fusion-r56 only, final3-epoch checkpoint. Two-GPU distributed fit; periodic resumable checkpoints.
- `compress.py`, `truncate.py`: the prior rank study's exact Gram-eigenspace compression helper, copied locally to make the dependency self-contained. Rank2 is compressed from rank56, not separately trained.
- `evaluate_r2.py`: one fixed LoRA target, AR/original/fusion-r56/fusion-r2, same128 prompts and8192 cap, acceptance counters and exact outputs.
- `pipeline_r2.py`: durable orchestration, recorded Slurm IDs, four-GPU aggregate cap, finite stage timeouts, fail-closed checks. Reuses the full AR controls for the eight-prompt learned-drafter checks; no redundant AR evaluation wave.
- `report.py`: final exactness, timing/speedup, acceptance survival, training losses/time, storage, memory and GPU-cost tables. Writes `experiment_logs/2026-09-08_dflash_kicad_mapping.md` after measurements complete.

Validation evidence lives in `validation/`, not separate experiment logs. `setup/jobs.json`, `state.json`, the root budget ledger and Slurm are authoritative for restart; inspect them before submitting anything. Earlier bounded source versions are retained for provenance, not production entry points.

Remote root: `/tmp/yashas.kotre/spec_decode/experiments/dflash_kicad_mapping_20260908` on node06 L40S. Large caches/checkpoints stay there. Code, resolved inputs, compact validation/results and the final report are local. The read-only opsd environment and prior pinned model/SpecForge/runtime files are reused within existing authorized locations.

Completed: all three speculative variants match the LoRA AR target on 128/128 prompts. Rank56/rank2 achieve 1.2660×/1.2346× original-drafter speed and acceptance lengths 7.5048/7.3211 versus 5.9526. Fit: 636.9 seconds on two GPUs. Final report is linked in the repository report index; `results/final.json` contains complete metrics/costs. Learned factors are backed up locally in `modules/full/`; merged model exports and dense caches remain on node06. No jobs remain active.
