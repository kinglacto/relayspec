# Eq. 5 explained from scratch: what each term does, with every result

Open in Markdown preview (VS Code: `Ctrl+Shift+V`) so the math renders.

Pair everywhere: Qwen3-8B (new target) ← Qwen3-4B (original target), canonical recipe, only the loss changed.
Sources:
- **E6** (one seed per arm, full throughput evaluation): `rebuttal/runs/t1_objectives_20261107/results/tables.md`,
  training logs summarized in `rebuttal/notes/eq5_optimization_theory.md`.
- **X6** (3 seeds for "both" and "fused only", 1 for "per-stream only"; development-set τ; diagnostics):
  `rebuttal/runs/x6_eq5_mechanics_20261110/results/X6_RESULTS.md`.

---

## 1. Setup

### Streams

Qwen3-4B and Qwen3-8B are transformers with 36 transformer layers. After each transformer layer, every token position has a
hidden-state vector: 2,560 numbers for Qwen3-4B, 4,096 for Qwen3-8B.

DFlash taps the hidden states after **five** fixed transformer layers: **1, 9, 17, 25, 33** (0-indexed). Each tapped hidden
state is a **stream**.

| Stream | Taken after transformer layer | Width, Qwen3-8B (new) | Width, Qwen3-4B (original) |
|---|---:|---:|---:|
| $h_1$ / $y_1$ | 1 | 4,096 | 2,560 |
| $h_2$ / $y_2$ | 9 | 4,096 | 2,560 |
| $h_3$ / $y_3$ | 17 | 4,096 | 2,560 |
| $h_4$ / $y_4$ | 25 | 4,096 | 2,560 |
| $h_5$ / $y_5$ | 33 | 4,096 | 2,560 |

$h_i$ = Qwen3-8B's stream, $y_i$ = Qwen3-4B's stream at the same layer, same text. Map $W_i$ turns $h_i$ (4,096 numbers)
into something that should look like $y_i$ (2,560 numbers).

### What the drafter reads

The drafter's frozen fusion layer `fc` is applied to the five mapped streams side by side. A linear layer applied to
pieces placed side by side is the same as each piece times its own block of the layer, added up:

$$
z = F_1W_1h_1 + F_2W_2h_2 + F_3W_3h_3 + F_4W_4h_4 + F_5W_5h_5, \qquad c = \mathrm{RMSNorm}(z)
$$

The drafter reads **only** $c$. **So the drafter sees the sum of the five streams' contributions, never a single stream.**

### The two terms of Eq. 5

| Term | What it compares | Where |
|---|---|---|
| Per-stream term | each mapped stream $W_ih_i$ with $y_i$, one stream at a time | before `fc` and before RMSNorm |
| Fused term | the drafter's input $c$ with the original drafter input $c^o = \mathrm{RMSNorm}(\sum_i F_iy_i)$ | after `fc` and RMSNorm |

Both are relative errors: $\lVert \text{prediction} - \text{target}\rVert^2 / \lVert \text{target}\rVert^2$.

Three training arms: **both terms (Eq. 5)**, **fused only**, **per-stream only**.

---

## 2. All results in one place

### 2.1 Throughput (E6, one seed each)

| Trained on | MATH | GSM8K | Code | Chat | HM × native | τ (geo. mean) |
|---|---:|---:|---:|---:|---:|---:|
| Both terms (Eq. 5) | 0.984 | **0.981** | **0.840** | **0.906** | **0.924** | **5.11** |
| Fused only | **0.993** | 0.969 | 0.824 | 0.902 | 0.917 | 5.06 |
| Per-stream only | 0.972 | 0.975 | 0.832 | 0.889 | 0.913 | 5.06 |

### 2.2 Final errors (X6, held-out positions)

| Trained on | Per-stream error | Fused error (what the drafter gets) |
|---|---:|---:|
| Both terms (Eq. 5) | 0.087 | 0.147 |
| Fused only | **19.5** | **0.141** |
| Per-stream only | **0.081** | 0.160 |

Each single-term arm wins its own term and loses the other. Both terms is close to the best on both.

### 2.3 Development-set τ, 3 seeds (X6)

| Trained on | MATH | GSM8K | Code | Chat | Geo. mean (seed range) |
|---|---:|---:|---:|---:|---:|
| Both terms (Eq. 5) | **7.491** | **6.270** | **4.991** | **2.691** | **5.011** (5.002–5.026) |
| Fused only | 7.434 | 6.260 | 4.916 | 2.643 | 4.959 (4.946–4.973) |

Higher on every task and every seed; the seed ranges do not overlap. The gain is about 1%.

### 2.4 Training-data size (X6, seed 42, geo-mean development τ)

| Trajectories | 2,048 | 4,096 | 16,384 |
|---|---:|---:|---:|
| Both terms (Eq. 5) | **4.400** | **4.753** | **5.007** |
| Fused only | 4.370 | 4.665 | 4.946 |

### 2.5 Errors during training (E6 logs)

| Trained on | Per-stream error at 10% / 50% / end | Fused error at 10% / 50% / end |
|---|---|---|
| Both terms (Eq. 5) | 0.199 → 0.108 → 0.085 | 0.297 → 0.191 → 0.147 |
| Fused only | 13.4 → 20.9 → 22.1 (**rises**) | 0.185 → 0.148 → 0.141 |
| Per-stream only | 0.133 → 0.102 → 0.080 | 0.214 → 0.180 → 0.160 |

### 2.6 Seed-to-seed consistency (X6, distance between seeds' outputs)

| Trained on | Stream outputs $W_ih_i$ | Drafter input $c$ |
|---|---:|---:|
| Both terms (Eq. 5) | **0.068** | 0.052 |
| Fused only | 0.674 | **0.044** |

### 2.7 Off-distribution (X6): fused error on Code / Chat ÷ fused error on held-out math positions

| Trained on | Code | Chat | Per-stream error on held-out positions |
|---|---:|---:|---:|
| Per-stream only | **2.19** | **2.00** | 0.081 (most faithful) |
| Both terms (Eq. 5) | 2.25 | 2.09 | 0.087 |
| Fused only | 2.32 | 2.17 | 19.5 (least faithful) |

**The more faithful the streams, the less the drafter's input degrades on domains it was not fitted on**, on both
Code and Chat. (Absolute fused error off-distribution is about equal across arms; this is the relative degradation.)

### 2.8 Training stability (E6 logs; X6 seeds in brackets)

| Trained on | Loss spikes | Largest jump | Typical gradient size | Gradient variability (2nd half) | Updates clipped |
|---|---:|---:|---:|---:|---:|
| Fused only | 0 [0–1] | ×1.4 | 0.04 | 0.24 | 0.4% |
| Per-stream only | **52** | **×5.4** | 0.12 | **1.88** | 9.4% |
| Both terms (Eq. 5) | 1 [3–4] | ×2.2 | 0.67 | 0.71 | 28% (5% in 2nd half) |

### 2.9 Pre-registered X6 predictions

| Prediction | Verdict |
|---|---|
| Fused-only maps ≥ 3× farther apart across seeds than Eq. 5 (weights) | not held (0.497 vs 0.406) |
| Fused-only streams far apart across seeds while drafter input is not | held |
| Fused-only degrades more off-distribution | held |
| Eq. 5 has a smaller seed spread of τ | held |
| Eq. 5 degrades less with scarce data | not held |
| Conditioning predictions (interlacing gap) | partly not held |

---

## 3. Why fused-only has a "trough" of equally good solutions

**Flat direction** = a way of changing the maps that does not change the loss. **Trough** = the best solutions are not
one point but a whole connected family; training reaches the family but nothing decides where in it to stop.

Fused-only has two kinds of flat directions.

### 3.1 RMSNorm ignores overall size (exact)

RMSNorm divides a vector by its size: $(3,4) \to (0.6, 0.8)$ and $(6,8) \to (0.6,0.8)$. Multiplying all five maps by the same
positive number gives the same $c$, hence the same fused loss.

Its gradient shows the same thing:

$$
\frac{\partial\,\mathrm{RMSNorm}(z)}{\partial z} = \frac{\sqrt d}{\lVert z\rVert}\,\mathrm{diag}(g)\,(I - \hat z\hat z^\top), \qquad \hat z = z/\lVert z\rVert
$$

- $(I - \hat z\hat z^\top)$ removes the part of any gradient that points along $z$: no signal about overall size.
- $1/\lVert z\rVert$: the gradient shrinks when $z$ is large. No single position can produce a huge gradient
  (this is why fused-only is the smoothest run, 2.8).

### 3.2 Errors can be moved between streams (near-exact)

The drafter reads the **sum** $z = \sum_i F_iW_ih_i$. If two streams contain the same information, that information's
contribution to the sum can come from either stream, and the sum cannot tell which.

**Why streams contain the same information.** A transformer layer does not replace the hidden state; it **adds** an update
to it (the residual stream). The hidden state after layer 17 is the one after layer 9 plus eight updates, so much of it is
shared.

**How we measured "same information": canonical correlation.**
- Pick weights $u$ (4,096 numbers) for stream 2 and weights $v$ (4,096 numbers) for stream 3. Such a weight list is called a
  **direction**.
- For every token $t$, compute one number from each stream: $u\cdot h_2(t)$ and $v\cdot h_3(t)$ (a projection).
- Over all 250,330 tokens this gives two lists of numbers. Their ordinary correlation says how well the two projections
  track each other (1.000 = identical up to scale).
- Canonical correlation picks the $u, v$ with the highest correlation, then the next pair that captures something
  different, and so on: at most 4,096 pairs. It is one standard matrix calculation (an SVD of a 4,096 × 4,096 matrix,
  about a second on a GPU), not a search.

| Streams (transformer layers) | Top correlation | Pairs with correlation ≥ 0.99 |
|---|---:|---:|
| $h_1$–$h_2$ (1 and 9) | 0.9992 | 27 |
| $h_2$–$h_3$ (9 and 17) | 1.0000 | 53 |
| $h_3$–$h_4$ (17 and 25) | 1.0000 | 18 |
| $h_4$–$h_5$ (25 and 33) | 1.0000 | 35 |
| $h_1$–$h_5$ (1 and 33) | 0.9990 | 5 |

**How one matched pair gives a flat direction.** If $u\cdot h_2(t) \approx v\cdot h_3(t)$ on every token, pick any vector
$a$ and change two maps:

- $W_2 \to W_2 + a\,u^\top$: stream 2's contribution to $z$ gains $F_2a\,(u\cdot h_2(t))$;
- $W_3 \to W_3 - b\,v^\top$ with $F_3b = F_2a$: stream 3's contribution loses $F_2a\,(v\cdot h_3(t))$.

Change of the sum on each token: $F_2a\,(u\cdot h_2(t) - v\cdot h_3(t)) \approx 0$. The drafter's input and the fused loss
do not change, but streams 2 and 3 are now wrong by an arbitrary amount. Each matched pair is one such hiding place
(and works for any choice of $a$). This is exactly what fused-only training did: per-stream error 19.5.

### 3.3 Counting the flat directions directly

The curvature of a squared-error loss near a good fit depends only on the input data (the standard Gauss–Newton
approximation), so it can be computed from the features without training. Directions with curvature below
$10^{-8}$ × the steepest direction are essentially flat:

| Loss term | Directions | Essentially flat |
|---|---:|---:|
| Fused term (all five streams together) | 20,480 | **3,863** |
| Per-stream term, each of the five streams | 4,096 each | **0** |

The per-stream term judges each stream on its own, so no error can hide behind another stream.
**Adding the two terms adds their curvatures**: every direction of Eq. 5 is curved, so it has one well-defined answer.

### 3.4 Why fused-only keeps drifting during training

On the flat floor the true gradient is zero, but every mini-batch gives a slightly noisy gradient. Adam scales each
coordinate's step by that coordinate's recent typical gradient size, so even pure-noise gradients become steps of roughly
learning-rate size: a **random walk along the floor**, with nothing pulling back. That is the rising per-stream error in 2.5
(13.4 → 20.9 → 22.1) and the 10× larger seed-to-seed stream distance in 2.6.

---

## 4. "Why does stream faithfulness matter if the drafter never sees the streams?"

1. **The fused loss alone cannot choose.** Thousands of map sets give the same drafter input on the training features;
   fused-only training lands on an arbitrary, seed-dependent one (2.6). The per-stream term selects the one that actually
   translates each Qwen3-8B stream into the matching Qwen3-4B stream.
2. **The hidden cancellations hold only on data like the training data.** A faithful map translates each stream
   correctly on any input. A cancelling map is right only while the streams keep copying each other the same way they did
   on the training features. On new domains they copy each other differently, and the hidden errors stop cancelling.
   Measured: the more faithful the streams, the smaller the off-distribution degradation (2.7: per-stream only < both <
   fused only, on Code and on Chat).
3. **Acceptance is higher.** Both terms beat fused only on every task, every seed (2.3) and every data size (2.4).

Not claimable: fused-only's measured fused error is slightly lower than Eq. 5's (0.141 vs 0.147), so the gain is not
"better fused error"; the drafter input is equally consistent across seeds (2.6); and the gain is about 1%.

---

## 5. Why per-stream only is worse

The per-stream term weights every number of every stream equally. The drafter does not: it sees errors only after they pass
through `fc` and RMSNorm. The fusion blocks $F_i$ amplify some directions enormously and almost ignore others (condition
numbers about $10^4$–$10^6$). So:

- a tiny per-stream error in a direction $F_i$ amplifies becomes a large error in the drafter's input;
- effort spent on directions $F_i$ ignores is wasted.

Per-stream only optimizes the wrong measure: it has the best per-stream error but the worst drafter input (2.2: fused
error 0.160 vs 0.147), the lowest HM (2.1: 0.913) and the spikiest training (2.8).

---

## 6. Loss spikes

**Definition (ours).** An update whose training loss is more than 2× the median loss of the previous 100 updates, counted
after update 400.

**Why they happen (per-stream term).** The per-stream loss is a relative error $\lVert W_ih_i - y_i\rVert^2/\lVert y_i\rVert^2$.
At token positions where the original target's hidden state $y_i$ is unusually small, dividing by $\lVert y_i\rVert^2$ makes
that position's gradient huge. Adam makes it worse: its step size is set by the recent typical gradient, so after a calm
stretch one huge gradient produces a huge step. The maps overshoot, the loss jumps, and it recovers over the next updates.

**Why fused only has almost none.** RMSNorm divides by the size of the fused vector (3.1), so no position can produce a
huge gradient.

**Why both terms spikes far less than per-stream only, although it contains the unnormalized per-stream term:**

1. **Dilution (arithmetic, certain).** The spike test looks at the total loss. In "both", the total also contains the steady
   fused part, which is larger than the per-stream part (about 0.14 vs 0.08 late in training). A jump that doubles the
   per-stream part raises the total by only about a third, so it does not reach 2×.
2. **Clipping (likely, not proven).** Clipping caps each update's total gradient size at 1. In per-stream only the typical
   gradient is 0.12, so a 5× outlier (0.6) is still under the cap and goes through in full. In "both" the typical gradient
   is 0.67, so the same outlier pushes the total past 1 and the whole update is scaled down.

Stability favours fused only, so it stays out of the rebuttal.

---

## 7. Summary (the W2 argument)

- The fused term alone is under-determined: RMSNorm ignores overall size, and the five streams share near-identical
  components, so errors can be moved between streams without changing what the drafter reads. Measured: 3,863 essentially
  flat directions in the fused term, none in the per-stream term.
- The per-stream term alone measures the wrong thing: it ignores how the fusion amplifies errors, so the drafter's input is
  worse.
- Eq. 5 gets one well-defined, faithful solution with a near-best drafter input. It gives higher acceptance than fused only
  on every task, every seed and every data size, and the more faithful the streams, the less the drafter's input degrades
  on unseen domains.
