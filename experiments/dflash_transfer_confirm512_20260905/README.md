#512-prompt speculative confirmation

Four speculative pipelines only. Reuse the original128 observations and run384 additional prompts (indices128–511), without retraining or autoregressive reruns. Each worker uses one GPU and processes192 new prompts through all four pipelines. Native8 and mapped also repeat64 new prompts per worker in reverse order. The same prompt stays on the same GPU for every comparison.

The primary confirmation uses only the384 new prompts. The combined512 result is secondary because the original128 were already inspected and native/mapped originally ran on different GPUs. Report paired confidence intervals and token-normalized throughput; do not infer task accuracy or declare a win from the point estimate alone.

Files: [benchmark.py](benchmark.py), [worker0](worker_0.sh), [worker1](worker_1.sh), [configuration](config.json), and [runtime](runtime/transfer_runtime.py). All code executes on node12; these are matching local source files.
