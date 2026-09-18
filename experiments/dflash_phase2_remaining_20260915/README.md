# T2–T4 continuation

Isolated from the running T1 package. Same approved 16,384-example / 25% / three-epoch five-map MSE recipe. `data.py` and `reuse.py` explicitly request token lists from Transformers chat templates (`return_dict=False`). This avoids the Transformers 5 BatchEncoding default; it does not change prompt tokens. No GPU validation is claimed. All AR timing runs remain deferred.

## Resumed generation and capture

All new offline target rollouts use vLLM. Reuse 4,096 audited saved trajectories per transfer; fill only the missing 12,288. T3 pins the training template date to 11 Sep 2026 to preserve imported prompt IDs; its historical generation-cap metadata is absent, although every imported response is within 4,096 tokens. T4 retains shared-prefix alignment for paired features.

Rollout workers: T2 34173–34176, T3 34180–34181, T4 34182–34183. Feature checks 34184–34186 follow a worker per transfer. CPU completeness audits 34187–34189 depend on all respective workers succeeding. These checks do not authorize full feature capture until manually audited. AR is deferred; compatible native baselines must be reused.
