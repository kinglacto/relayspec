# L7 results (EAGLE-3, Qwen3-4B LoRA targets, E2 subset 43, Table 13 evaluator)

| Arm | math TPS | math x unadapted | math tau | nanocoder TPS | nanocoder x unadapted | nanocoder tau | kicad TPS | kicad x unadapted | kicad tau | HM x unadapted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lora_r128 | 118.96 | 1.67 | 5.758 | 121.54 | 1.49 | 5.741 | 149.52 | 2.03 | 7.319 | 1.700 |
| lora_r128_lr0.001 | 127.46 | 1.79 | 5.908 | 123.59 | 1.51 | 5.750 | 156.37 | 2.12 | 7.574 | 1.773 |
| lora_r302 | 121.49 | 1.71 | 5.752 | 119.79 | 1.46 | 5.749 | 151.54 | 2.05 | 7.454 | 1.709 |
| maps | 120.16 | 1.69 | 5.717 | 119.43 | 1.46 | 5.623 | 154.03 | 2.09 | 7.344 | 1.708 |
| maps_lr0.0003 | -- | -- | -- | -- | -- | -- | 155.35 | 2.10 | 7.502 | -- |

Unadapted control (saved, Table 13 denominator): math 71.19 TPS / tau 3.347, nanocoder 81.77 TPS / tau 3.852, kicad 73.82 TPS / tau 3.794
Table 13 (seed-42 maps, 3 passes): math 1.67x / tau 5.695, kicad 2.05x / tau 7.363, nanocoder 1.47x / tau 5.668

## Pre-registered reading

- lora_r128 vs maps / kicad: maps lead (TPS -0.029, tau -0.003)
- lora_r128 vs maps / math: matches (TPS -0.010, tau +0.007)
- lora_r128 vs maps / nanocoder: maps trail (TPS +0.018, tau +0.021)
- lora_r128_lr0.001 vs maps / kicad: maps trail (TPS +0.015, tau +0.031)
- lora_r128_lr0.001 vs maps / math: maps trail (TPS +0.061, tau +0.033)
- lora_r128_lr0.001 vs maps / nanocoder: maps trail (TPS +0.035, tau +0.023)
- lora_r302 vs maps / kicad: matches (TPS -0.016, tau +0.015)
- lora_r302 vs maps / math: matches (TPS +0.011, tau +0.006)
- lora_r302 vs maps / nanocoder: maps trail (TPS +0.003, tau +0.023)
- maps_lr0.0003 vs maps / kicad: maps trail (TPS +0.009, tau +0.022)

## Issues

- maps_lr0.0003/math: pass 0 missing
- maps_lr0.0003/math: pass 1 missing
- maps_lr0.0003/math: pass 2 missing
- maps_lr0.0003/nanocoder: pass 0 missing
- maps_lr0.0003/nanocoder: pass 1 missing
- maps_lr0.0003/nanocoder: pass 2 missing
