# SPEC.md — Grover-Style Retrieval Amplification Block (GRAB)

## Status
Codex-targeted implementation specification, v0.2.

## Purpose
GRAB is a family of retrieval/routing modules for normalized ML systems. The guiding motif is **mark -> mix -> sharpen**. The design borrows the reflection geometry of amplitude amplification, but the goal is classical ML utility, not quantum speedup.

## Non-goals
GRAB does not claim:
- a generic square-root search speedup on classical hardware,
- literal quantum phase kickback in ordinary neural networks,
- universal replacement of attention.

## Variants

### 1. HS-GRAB
A hidden-state update on the unit sphere using a product of two Householder reflections.

### 2. CS-GRAB
A coefficient-space amplifier operating over memory or expert logits.

### 3. HybridGRAB
CS-GRAB sharpens coefficients; retrieved direction feeds HS-GRAB.

## Common notation
- Batch: `B`
- Sequence: `L`
- Hidden dim: `D`
- Memories or experts: `K`
- Inner steps: `T`
- Hidden state: `h in R^D`
- Memory bank: `M in R^{K x D}`

Default implementation is real-valued and normalized.

## Retrieval scoring
Base scorer:

`s = beta * (h @ M^T) + bias`

`p = softmax(s)`

Retrieved direction:

`r = normalize(sum_i p_i * m_i)`

Support optional alternatives:
- top-k masked softmax,
- sparsemax or entmax,
- bilinear scorer,
- learned scorer MLP.

## Householder primitive
For unit vector `u`, define

`H(u) = I - 2 u u^T`

Properties:
- orthogonal,
- involutive,
- norm-preserving.

Implementation must avoid explicit `D x D` matrix materialization in the hot path. Apply Householder as:

`H(u)x = x - 2 u (u^T x)`

## HS-GRAB update
Given hidden state `h`, retrieved direction `r`, and anchor `c`:

`u = normalize(h - r)`

`v = normalize(h - c)`

`h_tilde = H(v) H(u) h`

Optional gated residual form:

`h_next = normalize((1 - alpha) * h + alpha * h_tilde)`

where `alpha in [0, 1]` is learned or configured.

### Anchor choices
Support:
- sequence mean,
- learned anchor,
- previous-layer state,
- externally supplied anchor.

Default: sequence mean over the current tensor block.

### Recurrence
Support `T >= 1` inner steps.
Defaults to `T in {1,2,4}` for experiments.

## CS-GRAB update
Let `z` be logits over `K` memories or experts, `b` base logits, and `g` a mark signal.

Centered update:

`z_next = z + eta * (g - mean(g)) + lambda * (b - mean(b)) - tau * grad_Omega(z)`

Then:

`alpha = softmax(z_next / temp)`

Support optional regularizers:
- entropy penalty,
- load-balance penalty,
- l2 penalty.

### Mark signal choices
Support:
- similarity score,
- router score,
- critic or value estimate,
- reconstruction error,
- contrastive margin.

## HybridGRAB
1. Run CS-GRAB over candidate coefficients.
2. Form retrieved direction from sharpened coefficients.
3. Run HS-GRAB on hidden state.

## API requirements

### PyTorch
Implement:
- `GRABConfig`
- `HouseholderOps`
- `HSGRAB`
- `CSGRAB`
- `HybridGRAB`
- `GRABMetrics`

### JAX
Mirror the same public contracts where practical.

## Inputs and shapes

### HS-GRAB
Primary input shape:
- `x: [B, L, D]`
- `memory: [K, D]` or `[B, K, D]`

Optional:
- `anchor: [B, L, D]` or broadcastable variant,
- `mask: [B, L]`,
- `memory_mask: [B, K]` or `[K]`.

Output:
- `y: [B, L, D]`
- `metrics: dict[str, Tensor]`

### CS-GRAB
Primary input shape:
- `base_logits: [B, L, K]`
- `mark_signal: [B, L, K]`

Output:
- `coeffs: [B, L, K]`
- `logits: [B, L, K]`
- `metrics`

## Stability requirements
- All normalize operations must use configurable epsilon.
- Degenerate directions must be handled explicitly.
- Repeated steps must not produce silent NaNs or exploding logits.
- Temperature and sharpening must be bounded by config.

## Degenerate direction policy
If `norm(h - r) < eps_dir`, skip the mark reflection by setting `u = None` and treating `H(u)` as identity. Same policy for the mix direction. Record counters in metrics.

## Instrumentation
Must report at least:
- input and output norms,
- cosine between `h` and `r`,
- cosine delta after update,
- gate statistics,
- number of skipped reflections,
- coefficient entropy,
- top-k mass,
- router load distribution,
- per-step metrics for recurrent mode.

## Training guidance
- Initialize gates small.
- Use gradient clipping in early experiments.
- Prefer shallow recurrence first.
- Compare against a matched-cost attention or routing baseline.

## Evaluation focus
- retrieval under distractors,
- MoE routing sharpness and balance,
- stability across many inner steps,
- long-context behavior,
- representation collapse or recovery diagnostics.
