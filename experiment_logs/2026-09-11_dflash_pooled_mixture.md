# Pooled AUF mapper: Explicit-ID mixture

One fusion-r56 alpha56 shared across GSM8K,KiCad,NanoCoder; target LoRAs active. Native and three-separate controls inherited from dflash_auf_serving_20260911, unchanged exact request manifests. New pooled and AR measurements:12clients,128requests/domain,2repeats,greedy/nonthinking,caps2048/8192/2048. Router reused without training.

Train on the exact union:4096 unique examples/domain,4096 response cap,dense feature cache with8 sampled anchors and15 mask labels. AUF L=sum(m*w*CE)/sum(m*w), detached strict-prefix correctness including first failure. Same native random-A/zero-B initialization,860160 parameters; target/body/norm/embed/head frozen. Round-robin domain-homogeneous global batches8 on2GPUs,microbatch2,accum2. Preserve per-domain shuffle/anchor seeds. Each domain gets2000 updates/16000presentations; pooled optimizer takes6000steps/48000presentations. Each triplet shares the original domain learning rate:100 warmup then cosine over2000 domain steps,peak1e-4;AdamW(.9,.999),eps1e-8,wd0,clip1. Shared optimizer history differs intentionally. Final checkpoint folded into BF16 fusion, no routing overhead for the pooled draft correction.

Pooled training: 27.12 wall minutes on2GPUs, 0.9041GPU-hours. Separate mapper fitting inherited: math3.83,KiCad10.51,NanoCoder4.54 minutes on2GPUs. Router fitting inherited0.944CPU seconds; no refit. Data generation/capture excluded from fit times.

| Repeat | Mode | Tokens/s | Acceptance length | Speed vs fresh AR | Fit wall min (2 GPUs) |
|---|---|---:|---:|---:|---:|
| 0 | native (inherited) | 1273.98 | 5.8553 | 6.5200 | — |
| 0 | three separate (inherited) | 1678.61 | 7.6782 | 8.5909 | 3.83 /10.51 /4.54 |
| 0 | one pooled | 1671.89 | 7.6170 | 8.5565 | 27.12 |
| 0 | AR | 195.39 | — | 1.0000 | — |
| 1 | native (inherited) | 1273.32 | 5.8553 | 6.5500 | — |
| 1 | three separate (inherited) | 1691.96 | 7.6782 | 8.7036 | 3.83 /10.51 /4.54 |
| 1 | one pooled | 1673.98 | 7.6170 | 8.6111 | 27.12 |
| 1 | AR | 194.40 | — | 1.0000 | — |

All1536 new outputs and finish reasons match existing selected-target AR references; AR mode has no draft model. Throughput includes workload drain; load/warmup/JIT excluded and retained separately. Counters,full15-position survival,TTFT/TPOT/latency/memory,source-domain router accuracy and per-domain latency are in results/oracle.json. Cross-trial ratios using inherited controls are not paired hardware-repeat estimates. Equal requests are not equal tokens/compute.

[
  {
    "repeat": 0,
    "pooled_vs_fresh_AR": 8.556494192997638,
    "pooled_vs_inherited_native": 1.312339422880064,
    "pooled_vs_inherited_separate": 0.9959970830501954,
    "inherited_separate_vs_fresh_AR": 8.590882783304712,
    "inherited_native_vs_fresh_AR": 6.5200313606517515
  },
  {
    "repeat": 1,
    "pooled_vs_fresh_AR": 8.611064751732115,
    "pooled_vs_inherited_native": 1.3146584983417102,
    "pooled_vs_inherited_separate": 0.9893727618051832,
    "inherited_separate_vs_fresh_AR": 8.703559552236507,
    "inherited_native_vs_fresh_AR": 6.550039240300031
  }
]
