# Pooled AUF mapper: Learned target router

One fusion-r56 alpha56 shared across GSM8K,KiCad,NanoCoder; target LoRAs active. Native and three-separate controls inherited from dflash_auf_serving_20260911, unchanged exact request manifests. New pooled and AR measurements:12clients,128requests/domain,2repeats,greedy/nonthinking,caps2048/8192/2048. Router reused without training.

Train on the exact union:4096 unique examples/domain,4096 response cap,dense feature cache with8 sampled anchors and15 mask labels. AUF L=sum(m*w*CE)/sum(m*w), detached strict-prefix correctness including first failure. Same native random-A/zero-B initialization,860160 parameters; target/body/norm/embed/head frozen. Round-robin domain-homogeneous global batches8 on2GPUs,microbatch2,accum2. Preserve per-domain shuffle/anchor seeds. Each domain gets2000 updates/16000presentations; pooled optimizer takes6000steps/48000presentations. Each triplet shares the original domain learning rate:100 warmup then cosine over2000 domain steps,peak1e-4;AdamW(.9,.999),eps1e-8,wd0,clip1. Shared optimizer history differs intentionally. Final checkpoint folded into BF16 fusion, no routing overhead for the pooled draft correction.

Pooled training: 27.12 wall minutes on2GPUs, 0.9041GPU-hours. Separate mapper fitting inherited: math3.83,KiCad10.51,NanoCoder4.54 minutes on2GPUs. Router fitting inherited0.944CPU seconds; no refit. Data generation/capture excluded from fit times.

| Repeat | Mode | Tokens/s | Acceptance length | Speed vs fresh AR | Fit wall min (2 GPUs) |
|---|---|---:|---:|---:|---:|
| 0 | native (inherited) | 1280.52 | 5.8560 | 6.5518 | — |
| 0 | three separate (inherited) | 1691.87 | 7.6798 | 8.6565 | 3.83 /10.51 /4.54 |
| 0 | one pooled | 1682.03 | 7.6188 | 8.6061 | 27.12 |
| 0 | AR | 195.45 | — | 1.0000 | — |
| 1 | native (inherited) | 1285.61 | 5.8560 | 6.5729 | — |
| 1 | three separate (inherited) | 1702.59 | 7.6798 | 8.7048 | 3.83 /10.51 /4.54 |
| 1 | one pooled | 1695.52 | 7.6188 | 8.6687 | 27.12 |
| 1 | AR | 195.59 | — | 1.0000 | — |

All1536 new outputs and finish reasons match existing selected-target AR references; AR mode has no draft model. Throughput includes workload drain; load/warmup/JIT excluded and retained separately. Counters,full15-position survival,TTFT/TPOT/latency/memory,source-domain router accuracy and per-domain latency are in results/learned.json. Cross-trial ratios using inherited controls are not paired hardware-repeat estimates. Equal requests are not equal tokens/compute.

[
  {
    "repeat": 0,
    "pooled_vs_fresh_AR": 8.606100936633515,
    "pooled_vs_inherited_native": 1.3135511588563147,
    "pooled_vs_inherited_separate": 0.9941832060660092,
    "inherited_separate_vs_fresh_AR": 8.656453744263017,
    "inherited_native_vs_fresh_AR": 6.551782074576138
  },
  {
    "repeat": 1,
    "pooled_vs_fresh_AR": 8.668657536086116,
    "pooled_vs_inherited_native": 1.3188400453437916,
    "pooled_vs_inherited_separate": 0.9958465788296484,
    "inherited_separate_vs_fresh_AR": 8.704812287725893,
    "inherited_native_vs_fresh_AR": 6.572940794974415
  }
]
