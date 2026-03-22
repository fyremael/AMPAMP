# TEST_PLAN.md

## 1. Mathematical invariants

### Householder
- [x] `H(u)` preserves norm within tolerance.
- [x] `H(u)(H(u)x) == x` within tolerance.
- [x] Two-reflection composition matches explicit matrix composition on tiny cases.

### HS-GRAB
- [x] Output shape matches input shape.
- [x] Output norms remain near 1 after normalization.
- [x] Degenerate mark direction is skipped safely.
- [x] Degenerate mix direction is skipped safely.
- [x] Recurrent mode returns per-step metrics.

### CS-GRAB
- [x] Softmax outputs sum to 1.
- [x] Centering subtracts mean correctly.
- [x] Entropy decreases when sharpening temperature decreases, holding other terms fixed.
- [x] Load-balance regularizer influences router distribution in the expected direction on synthetic data.

## 2. Numerical stability
- [x] No NaNs for random normalized inputs across a sweep of eps values.
- [x] No NaNs for near-identical `h` and `r`.
- [x] No exploding logits under 4 recurrent steps with bounded config.

## 3. Behavioral smoke tests

### Retrieval with distractors
Construct memories where exactly one prototype matches the hidden state and vary distractor count.
- [x] HS-GRAB or HybridGRAB improves cosine to target vs no-op baseline.
- [x] CS-GRAB increases top-1 coefficient mass on the true target on average.

### Routing sharpening
Create synthetic expert logits with small separation.
- [x] CS-GRAB reduces coefficient entropy.
- [x] Top-k mass increases.
- [x] Load balance is not catastrophically worse when regularizer is enabled.

## 4. Cross-framework parity
- [x] Torch and JAX produce close outputs on a shared seeded toy case.
- [x] Metrics agree qualitatively and numerically within tolerance where feasible.

## 5. API tests
- [x] Batch-only and batch-sequence inputs supported as documented or rejected with clear errors.
- [x] Memory masks and token masks behave as documented.
- [x] Broadcast anchors behave as documented.
