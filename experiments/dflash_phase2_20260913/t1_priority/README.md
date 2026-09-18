# T1 five-W optimization priority

The user paused the broader Phase2 work to investigate the negative native-relative gain. Retain existing results and do not overwrite them.

Target Qwen3-8B, frozen Qwen3-4B DFlash draft, same five full context maps and source embedding/head. Same cached trajectories and Transformers evaluation contract,32 anchors, batch8, AdamW, warmup5%, cosine decay, clipping1, weight decay0.

Initial trials:
- MSE: fresh4096 examples ×3 epochs, LR0.001 (closer to historical reconstruction recipe).
- AUF: continue the existing4096-example checkpoint for2 additional epochs at LR0.0001; restart optimizer/schedule. Total3 epochs including parent.
- Decaying CE: same continuation, gamma7.
- MSE: fresh16384 cached examples ×3 epochs, LR0.001.

`train.py` is the existing matched trainer with explicit epoch order/schedule and optional parent weights. Preflights use the first8 records of the existing full cache and test all epoch transitions/continuation paths before the corresponding fit is released. No new decoding or feature extraction. Node08 fits; node09 evaluates copied exports on all four unchanged128-prompt tasks. Native/AR measurements are reused. `driver.py` manages only these priority stages within the existing allocations; the broader driver remains stopped.

These are additional optimization trials, not replacements for the original matched one-epoch ablation. A positive result is not guaranteed. Any successful checkpoint has been selected with knowledge of these workloads; preserve that limitation and report all four workloads, not only a favorable row. Fit time for continuation must include parent fitting in total training cost.

Latest user constraint: three TOTAL epochs maximum. Cancel the six-epoch AUF extension and do not queue six-epoch MSE trials. Priority remains fresh16384-example AUF ×3 epochs; the existing4096 AUF/CE continuations sum to3 total epochs.
