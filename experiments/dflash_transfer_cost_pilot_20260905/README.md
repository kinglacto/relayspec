# Qwen3 transfer pilot source

All Python and shell files used by this experiment are present here. [Complete file list](FILES.md). Execution takes place on node12; these are local review copies of those exact files.

| Component | File |
|---|---|
| Faster, disjoint rollout shards (vLLM batch 128) | [generate_rollouts.py](fast128/generate_rollouts.py) |
| Parallel rollout + 4B feature capture | [worker_0.sh](fast128/worker_0.sh) |
| Parallel rollout + 8B feature capture | [worker_1.sh](fast128/worker_1.sh) |
| Native4/native8/naive128-prompt controls | [controls.sh](fast128/controls.sh) |
| Fit, export, validate, evaluate mapper | [fit_and_eval.sh](fast128/fit_and_eval.sh) |
| Cached naive teacher and mapped drafter attachment | [transfer_runtime.py](common/runtime_v3/transfer_runtime.py) |
| Actual request wall-clock benchmark | [benchmark_final.py](common/benchmark_final.py) |
| vLLM sparse paired feature capture | [capture_features.py](common/capture_features.py) |
| 16k context mapper optimizer | [train_mapper.py](common/train_mapper.py) |
| Compose mapper into one fusion matrix | [export_mapper.py](common/export_mapper.py) |
| Larger-plan C/E/H kernel cost measurements | [interface_cost.py](common/interface_cost.py) |
| 128-prompt paired results and cost forecast | [summarize.py](fast128/summarize.py) |
| Active configuration | [config.json](fast128/config.json) |

The runtime is vLLM 0.28.0+cu129 from the approved read-only opsd virtual environment. The custom worker retains upstream DFlash verification, sampling, paged KV and attention kernels. The naive teacher has independent KV and decode CUDA graphs; the mapped export uses a single composed context projection. The code does not claim global optimality across every engine configuration.

The former 1024-prompt schedule was cancelled. AR4/AR8 reuse their first 128 complete observations. No timing repetitions remain. Existing rollouts/features are reused, and only one 16k mapper is trained. No pretrained weights or runtime caches are mirrored here.
