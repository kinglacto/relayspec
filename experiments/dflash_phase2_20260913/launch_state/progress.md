# Phase 2 execution

Authorized end-to-end,8GPUs maximum. Allocations33942(node08) and33943(node09),4GPUs each. The machine-readable scope is `scope.json`:45 available fits including T4, with259 prepared stages including nine T1 EAGLE evaluation cells. Native/body-only T3 controls are unavailable and excluded explicitly.

Initial active stages: T1/T2/T3/T4 feature capture, T1 AR math/GSM, T3 AR math, T4 AR. T2 new-data preflight completed before full capture. The coordinator lives at `~/spec_decode/phase2_shared_audit/full_queue`; each released stage records `.claim`, `.done` or `.failed` and a separate log. No stage is complete merely because submitted. EAGLE and current mechanistic integration gates are queued within the same allocations; full release awaits their evidence.

Budget reservations are in `turing_budget.json`. Check remaining allocation time and reconcile terminal allocations before replacing them. Keep confirmed results and resumable checkpoints; never restart a live process based solely on observation timeout.

Current audit: EAGLE standalone and all five serving development gates released; all content disagreements were traced to actual BF16 target logits, with raw evidence backed up locally. Initial full T1 MSE/AUF/decay fits and T4 MSE/AUF/decay fits are complete. A P4 per-prompt residual diagnostic is prepared under `mechanism_extra/residuals.py`; it still needs a small runtime preflight before full execution and correlation/acceptance-survival aggregation. It does not change checkpoints or existing timing jobs.
