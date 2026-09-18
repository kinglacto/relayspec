# Mechanistic coverage of both papers

Checked against the current source documents and active compiled TeX inputs. Completed, in-scope analyses are included; explicitly excluded or unfinished studies are not represented as completed experiments. These checks verify document coverage, not independent reproduction of the experiments.

## LoRA paper — phase1.pdf

| Analysis | Location in the paper |
|---|---|
| Five-map architecture, identity initialization and folding | Main method; architecture appendix |
| Whole-map versus identity-preserving correction compression, higher ranks and repeats | Mechanistic protocols and complete interventions; all 76 live rows |
| Individual-map removal, correction strength and cross-domain swaps | Complete intervention tables |
| Radial/perpendicular corrections, matched dynamic controls and RMSNorm Jacobian | Mechanistic protocols, geometry and live intervention tables |
| Target-LoRA shift, shuffled-position comparison and subspace overlap | Per-stream geometry tables and interpretation |
| Fusion-sensitive/shift-sensitive subspace interventions | Complete live intervention tables |
| Equivalent export versus different optimization, SGD and actual-gradient Adam diagnostics | Gradient-coordinate subsection and both domain gradient tables |
| Historical fusion rank, seed, compression and full-map/body comparisons | Historical contracts and complete historical results |
| Constant correction, learned bias, joint bias/fusion, minimum-variance readers and random controls | Historical steering interpretation and complete tables |
| Workload versus target adaptation, subtitles and NanoCoder negative controls | Historical workload and objective tables |
| AUF individual/pooled geometry and first-failure interventions | All 57 principal fixed-prefix rows; four further geometry/finite-difference/cosine/survival tables, including 12 derivative controls |

The current `wmech.md` hash matches the paper's interpretation provenance. Both the sweep and historical-cell checks pass. Historical rank-56 probes are not attributed to five-map AUF. Fixed-prefix length, CE, energy, live acceptance and latency retention retain their separate definitions. Stopped KiCad five-map extensions remain excluded under the existing scope.

## Cross-transfer paper — phase2.pdf

| Analysis | Location in the paper |
|---|---|
| MSE versus cold AUF/decay live performance | Mechanism section; probe table 01 |
| Context reconstruction and per-layer alignment | Probe tables 02–03 |
| Identical held-out inputs, anchors and labels on all four tasks | Probe tables 04–07 |
| Live interpolation from token-trained maps toward MSE | Main intervention figure and probe table 08 |
| MSE-to-AUF warm refinement | Probe table 09 and refinement results |
| AUF map removal, sensitive/random subspaces, update rank, radial/perpendicular interventions | Probe table 10; incomplete Code interventions explicitly identified |
| Matrix/update/fused-update/activation spectra | Probe tables 11–12 |
| Rectangular identity initialization and learning-rate confounding | Probe tables 13–15 |
| Local logit-margin bound, prefix-survival identity, optimization factorization and distribution-weighted compression | Analytical interpretation appendix, with assumptions and limits |

All 247 numerical rows in the 15 probe tables match `phase2_probe.md`; its frozen snapshot matches the current root document. The recipe-definition table is expressed in the method/protocol text. MSE compression success is not inferred from AUF interventions or energy spectra.

## Table 3 correction

The cross-transfer serving summary previously enlarged the table with `resizebox` and placed T3 absolute tokens/s in the same panel as native-relative ratios. It now uses normal-sized text, right-aligned numerical columns, and separate ratio/rate panels. Every numerical value is unchanged. The PDF and source archive have been rebuilt and layout/reference checks pass.
