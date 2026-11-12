# A7: rank and conditioning of the learned merged fusion (maps F·W vs direct F + D), tuned L1 fits (2026-11-11)

Script `a7_spectra.py`, job 64202 (node08 CPU), output `a7_spectra.json`. Exported BF16 fc (2560 x 12800) vs the base
drafter's F. Values: subset 43 / subset 44. Per-block condition numbers are dominated by the BF16 rounding floor
(they swing by 10-100x between subsets) and are not reported; the full fc is well above that floor.

| Fit | full fc cond. | full fc eff. rank | update ‖ΔM‖/‖F‖ | update eff. rank | dirs for 90% of update | update share in F's top 10% dirs | in F's bottom 50% |
|---|---|---|---|---|---|---|---|
| Base F | 76.8 | 763.5 | — | — | — | — | — |
| Maps, GSM8K (1e-4) | 103.4 / 105.6 | 611 / 601 | 0.28 / 0.29 | 24 / 23 | 53 / 51 | 96.6% / 96.8% | 0.2% / 0.2% |
| Maps, KiCad (3e-3) | 995 / 1118 | 23 / 21 | 4.53 / 4.69 | 18 / 17 | 40 / 36 | 96.6% / 96.8% | 0.2% / 0.2% |
| Maps, NanoCoder (1e-4) | 110.3 / 112.6 | 577 / 570 | 0.28 / 0.29 | 21 / 20 | 53 / 48 | 96.8% / 97.0% | 0.2% / 0.2% |
| Direct, GSM8K (1e-3) | 76.6 / 76.5 | 764 / 764 | 0.056 / 0.056 | 450 / 455 | 605 / 610 | 39.1% / 39.0% | 14.2% / 14.1% |
| Direct, KiCad (3e-3) | 77.2 / 77.3 | 753 / 755 | 0.124 / 0.118 | 277 / 286 | 374 / 377 | 45.8% / 43.6% | 14.1% / 14.8% |
| Direct, NanoCoder (3e-4) | 76.8 / 76.8 | 763 / 764 | 0.020 / 0.020 | 438 / 441 | 639 / 639 | 36.4% / 36.3% | 14.4% / 14.3% |
