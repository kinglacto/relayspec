# Fusion, fusion blocks, and the two terms of Eq. 5

## 1. What the fusion is

DFlash reads hidden states from 5 layers of the target. For Qwen3-4B each is 2,560 wide: $h_1, \dots, h_5$.
The drafter **concatenates** them and applies one linear layer (`fc`), then RMSNorm:

$$
z \;=\; F\,[h_1; h_2; h_3; h_4; h_5], \qquad F \in \mathbb R^{2560 \times 12800}, \qquad c \;=\; \mathrm{RMSNorm}(z).
$$

In code: `target_hidden = hidden_norm(fc(cat(h_1, ..., h_5)))`. The drafter reads only $c$ (as attention context).

**Fusion blocks.** Split $F$ column-wise into five $2560 \times 2560$ blocks, $F = [F_1\ F_2\ F_3\ F_4\ F_5]$. A matrix
times a concatenation is a sum of block products:

$$
F\,[h_1;\dots;h_5] \;=\; \sum_{i=1}^{5} F_i\, h_i .
$$

So "the fusion" is concatenate-then-project, and "fusion block $F_i$" is the slice of `fc` that reads stream $i$.

| Drafter | Streams | Fusion `fc` | Output used |
|---|---:|---|---|
| Qwen3-4B DFlash | 5 | $2560 \times 12800$ | only $\mathrm{RMSNorm}(\text{fc}(\cdot))$ |
| Qwen3-8B DFlash | 5 | $4096 \times 20480$ | only $\mathrm{RMSNorm}(\text{fc}(\cdot))$ |
| Qwen3-4B EAGLE-3 | 3 | $2560 \times 7680$ | $\mathrm{RMSNorm}(\text{fc}(\cdot))$ **and** the unnormalized $\text{fc}(\cdot)$ via a residual connection |

## 2. Where the maps and the direct update act

| Method | Fused context before RMSNorm | Folds into a new `fc` at inference |
|---|---|---|
| Native drafter | $\sum_i F_i h_i$ | — |
| Maps (RelaySpec) | $\sum_i F_i\, W_i\, h_i$ | $[F_1W_1 \ \cdots\ F_5W_5]$ |
| Direct update | $\sum_i (F_i + D_i)\, h_i$ | $[F_1{+}D_1 \ \cdots\ F_5{+}D_5]$ |

The maps act on each stream **before** the fusion; the direct update edits the fusion blocks themselves.

## 3. The two terms of the reconstruction loss (Eq. 5)

For target replacement, $h_i$ is the **new** target's layer-$i$ feature and $y_i$ the **original** target's feature for
the same text. With the relative error $D(a,b) = \lVert a-b\rVert^2 / \lVert b\rVert^2$:

$$
\ell \;=\; \underbrace{\frac{1}{5}\sum_{i=1}^{5} D\big(W_i h_i,\; y_i\big)}_{\text{per-stream term}}
\;+\; \underbrace{D\big(\hat c,\; c\big)}_{\text{fused-context term}},
$$

$$
\hat c = \mathrm{RMSNorm}\big(F\,[W_1h_1;\dots;W_5h_5]\big), \qquad c = \mathrm{RMSNorm}\big(F\,[y_1;\dots;y_5]\big).
$$

| | Per-stream term | Fused-context term |
|---|---|---|
| Compares | each mapped stream $W_i h_i$ with the original target's stream $y_i$ | the drafter's input from the mapped streams, $\hat c$, with the one from the original target, $c$ |
| Where | **before the fusion**: no $F$, no RMSNorm, each layer separately | **after the fusion and RMSNorm**: exactly what the drafter reads |
| Number of terms | 5 (averaged) | 1 |
| Weights errors by | every coordinate of every stream equally | how much $F$ amplifies each direction, after normalization |
| Says | "each mapped layer should look like the original target's layer" | "what the drafter sees should look like what it saw with the original target" |

So the split is not only before/after RMSNorm: the per-stream term is before **both** the fusion $F$ and RMSNorm.

## 4. Why both terms

The drafter only reads $\hat c$, so the fused term alone decides the drafter's behaviour. But it is **under-determined**:
many sets of maps give the same $\hat c$, because errors in different streams can cancel through $F$
($\sum_i F_i e_i \approx 0$ with large individual errors $e_i$). The per-stream term selects the solution in which every
stream is individually faithful.

Measured (1TGT W2 ablation, Qwen3-8B ← Qwen3-4B, canonical recipe, only Eq. 5 changed):

| Trained on | Final per-stream error | Final fused-context error |
|---|---:|---:|
| Both terms (Eq. 5) | 0.083 | 0.143 |
| Fused context only | 19.3 | 0.137 |
| Per-stream only | 0.078 | 0.156 |

| Trained on | MATH | GSM8K | Code | Chat | HM × native | τ (geo. mean) |
|---|---:|---:|---:|---:|---:|---:|
| Both terms (Eq. 5) | 0.984 | 0.981 | 0.840 | 0.906 | 0.924 | 5.11 |
| Fused context only | 0.993 | 0.969 | 0.824 | 0.902 | 0.917 | 5.06 |
| Per-stream only | 0.972 | 0.975 | 0.832 | 0.889 | 0.913 | 5.06 |

Fused-only training reaches the same fused error with streams far from the original target's (per-stream error 19.3
vs 0.08), and transfer throughput is nearly the same either way: the per-stream term mainly determines **which** maps
are learned.

Sources: `experiments/dflash_auf32_20260912/model.py`, upstream `modeling_dflash.py` (line 207),
`experiment_logs/dflash_cross_size.md` (loss definition), `rebuttal/runs/t1_objectives_20261107/results/tables.md` (E6).
