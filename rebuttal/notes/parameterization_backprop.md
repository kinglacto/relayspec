# Maps vs direct update: same function class, different optimization trajectories

Short answer: **yes.** The two parameterizations can represent exactly the same merged blocks (when $F_i$ is full
rank), but gradient descent moves through that set differently, so the two runs follow different trajectories and, in
general, end at different weights. The difference is a **preconditioner made of $F_i$**.

## 1. Setup (one stream $i$; drop the index)

| Symbol | Shape | Meaning |
|---|---|---|
| $h_t$ | $d_\text{in}$ | target feature of this stream at position $t$ |
| $F$ | $d \times d_\text{in}$ | frozen fusion block of the drafter |
| $M$ | $d \times d_\text{in}$ | merged block the drafter actually uses |
| $z_t = \sum_i M_i h_{i,t}$ | $d$ | fused context before RMSNorm |
| $\delta_t = \partial L / \partial z_t$ | $d$ | upstream gradient arriving at the fusion |

Two parameterizations of the same $M$:

| | Merged block | Trained parameter | Start |
|---|---|---|---|
| **Maps** | $M = F\,W$ | $W \in \mathbb R^{d_\text{in}\times d_\text{in}}$ | $W_0 = I$ $\Rightarrow M_0 = F$ |
| **Direct update** | $M = F + D$ | $D \in \mathbb R^{d\times d_\text{in}}$ | $D_0 = 0$ $\Rightarrow M_0 = F$ |

Both start from the same drafter. If $F$ is invertible, $D = F(W - I)$ and $W = I + F^{-1}D$ map one onto the other, so
both can reach exactly the same set of $M$.

## 2. Backprop

**Gradient with respect to the merged block** (identical for both, it only depends on $M$):

$$
G \;:=\; \frac{\partial L}{\partial M} \;=\; \sum_t \delta_t\, h_t^{\top} \qquad (d \times d_\text{in}).
$$

**Direct update.** $M = F + D$ with $F$ constant, so $\partial M / \partial D$ is the identity:

$$
\frac{\partial L}{\partial D} \;=\; G .
$$

**Maps.** $M = F W$, so by the chain rule for a matrix product ($dM = F\,dW$):

$$
\frac{\partial L}{\partial W} \;=\; F^{\top} G \qquad (d_\text{in} \times d_\text{in}).
$$

The maps' gradient is the same signal $G$, **pulled back through $F^{\top}$**.

## 3. What one step does to the merged block $M$

Same learning rate $\eta$, same starting point $M_0 = F$, same $G$.

**Plain gradient descent (SGD):**

| | Parameter step | Resulting change of $M$ |
|---|---|---|
| Direct | $\Delta D = -\eta\, G$ | $\Delta M = -\eta\, G$ |
| Maps | $\Delta W = -\eta\, F^{\top} G$ | $\Delta M = F\,\Delta W = -\eta\, \underbrace{F F^{\top}}_{\text{preconditioner}} G$ |

So the maps take the direct-update step **multiplied on the left by $F F^{\top}$** ($d \times d$, symmetric positive
definite when $F$ has full row rank). Write the SVD $F = U \Sigma V^{\top}$; then $F F^{\top} = U \Sigma^2 U^{\top}$:

- along an output direction $u_k$ with singular value $\sigma_k$, the maps move $M$ **$\sigma_k^2$ times as fast** as the
  direct update does;
- large-$\sigma$ directions move fast, small-$\sigma$ directions barely move.

The two steps point in the **same direction only if $F F^{\top} \propto I$** (i.e. $F = s\,Q$ with $Q$ orthogonal). Our
blocks are far from that: their condition numbers are $\kappa(F_i) \approx 10^{4}$–$10^{6}$, so $\sigma_k^2$ spans
$10^{8}$–$10^{12}$.

**Adam (what we actually use).** Adam rescales each **parameter coordinate** by its own running RMS:

| | Parameter step | Resulting change of $M$ |
|---|---|---|
| Direct | $\Delta D = -\eta\, \mathrm{Adam}(G)$ | $\Delta M = -\eta\, \mathrm{Adam}(G)$ |
| Maps | $\Delta W = -\eta\, \mathrm{Adam}(F^{\top} G)$ | $\Delta M = -\eta\, F\, \mathrm{Adam}(F^{\top} G)$ |

where $\mathrm{Adam}(g) = \hat m / \sqrt{\hat v}$ is roughly a per-coordinate sign-like, unit-sized step.

- **Direct:** each entry of $M$ moves by about $\eta$ per step.
- **Maps:** each entry of $W$ moves by about $\eta$, and that unit-sized step is then multiplied by $F$, so entries of
  $M$ move by about $\eta \cdot \lVert F\rVert_F/\sqrt d$ (the gain), mixed across rows by $F$.

Adam removes most of the $\sigma^2$ spread of plain SGD (it normalizes in $W$-space), but two differences remain:
1. **Scale:** the maps' step in $M$ is about **gain × larger** at the same $\eta$, hence the direct update needs a
   learning rate roughly gain × larger to move $M$ as fast. (DFlash gain ≈ 9.4: maps best at $10^{-4}$, direct at
   $10^{-3}$.)
2. **Coordinates:** Adam's per-coordinate normalization happens in different coordinate systems ($W$ vs $D$), and $F$
   is not a scaled orthogonal matrix, so even after matching scale the steps are not parallel.

## 4. A 2×2 example

Take $F = \begin{pmatrix} 10 & 0 \\ 0 & 1 \end{pmatrix}$ (gain $\sqrt{(100+1)/2} \approx 7.1$) and a gradient
$G = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$.

| | $\Delta M$ under SGD, $\eta = 0.01$ |
|---|---|
| Direct | $-0.01 \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$ |
| Maps | $-0.01 \begin{pmatrix} 100 & 0 \\ 0 & 1 \end{pmatrix}$ |

Same starting block, same gradient, very different moves: the maps push the first row 100× harder. Under Adam the
maps' $\Delta W$ is $\approx -0.01\,\mathrm{sign}(F^\top G) = -0.01\,I$, so $\Delta M = F\Delta W = -0.01\,\mathrm{diag}(10, 1)$:
first row 10× harder (the gain-like factor), second row the same as direct.

## 5. Consequences

| Statement | Status |
|---|---|
| Same set of reachable merged blocks (full-rank $F$) | **Exact** (bijection $D = F(W - I)$) |
| Same starting drafter | **Exact** ($W_0 = I$, $D_0 = 0$) |
| Same trajectory at the same learning rate | **No**: steps differ by $F F^{\top}$ (SGD) or by $F$ and Adam's coordinates (Adam) |
| Same trajectory after rescaling the learning rate | **No in general** (only if $F = sQ$, orthogonal $Q$, and SGD); approximately, Adam's scale gap is the gain |
| Same final quality once each is tuned | **Empirically yes** (tuned comparison: HM 1.440 vs 1.443) |
| Rescaling $F \to sF$ (same drafter function) | Maps: gradient $F^\top G$ unchanged (the $s$ in $F$ cancels the $1/s$ RMSNorm puts on $G$), trajectory unchanged. Direct: gradient $G/s$, equivalent to learning rate $\eta/s$ (Proposition A) |

This is exactly the reviewer's "parameterization-induced preconditioning": the maps are a reparameterization whose
gradient is preconditioned by the frozen fusion. It explains why the Table 21 comparison at one shared learning rate
was not a fair test, why each needs its own learning rate, and why, once tuned, they reach the same throughput.
