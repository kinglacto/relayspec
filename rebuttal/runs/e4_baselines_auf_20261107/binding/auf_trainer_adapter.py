"""E4 G1 substitution adapter for the OmniDraft arm (2026-11-07). PROPOSED; needs the lead's review.

Why an adapter: the partner's OmniDraft trainer (train_omnidraft.py) has no module-level loss name. It selects the loss
by passing `objective=a.objective` to build.build(), and its argparse restricts --objective to {rkl, kl}. build.build()
itself already supports objective="auf" for every method (it calls objectives_auf.configure(wrapper, "auf"), the AUF
path of the Table 6 RelaySpec+AUF and SD2+AUF runs). e4_loss_swap.py therefore rebinds the single load of the name
`build` in train_omnidraft.main() to build_auf below, which forwards every argument unchanged except objective.

Known side effects (reported in binding/partner_binding.json, g1_open_issues):
  * train_omnidraft.batches() still receives a.objective == "rkl", so it still loads the target-hidden cache and passes
    it as target_last_hidden_states. With AUF configured the upstream OnlineDFlashModel.forward ignores that tensor when
    collect_detailed_metrics=False (dflash_family_model.py, aligned_target_hidden), so the loss is AUF only; the cache
    must still exist (extract_features.py writes it in the same pass as the 5-tap cache).
  * summary.json records "objective": "RKL" (a.objective.upper()); the executed loss is AUF. Audits must use the run
    contract (loss_switch) and the E4_LOSS_SWAP stderr line, not that label.
"""
from build import build as _partner_build   # partner build.py (pinned)


def build_auf(domain, num_anchors=32, method="sd2", objective="auf", train_drafter=False):
    if method != "omnidraft" or objective != "rkl" or train_drafter:
        raise ValueError(f"E4 OmniDraft adapter called outside the OmniDraft rKL fit: {method!r} {objective!r} {train_drafter!r}")
    return _partner_build(domain, num_anchors=num_anchors, method=method, objective="auf", train_drafter=train_drafter)
