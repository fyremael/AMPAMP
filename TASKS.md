# TASKS.md

## Milestone 0 — repo hygiene
- [x] Add `pyproject.toml` with minimal dependencies.
- [x] Add lint and test commands to README.
- [x] Ensure package import paths work for both torch and jax modules.

## Milestone 1 — utilities
- [x] Implement `l2_normalize` with epsilon and tests.
- [x] Implement masked softmax utility.
- [x] Implement entropy and top-k mass helpers.
- [x] Implement cosine similarity helpers.

## Milestone 2 — Householder core
- [x] Implement vectorized Householder application without explicit full matrix creation.
- [x] Implement composition of two reflections.
- [x] Add tests for involution, orthogonality action, and norm preservation.
- [x] Add degenerate-direction handling and metrics.

## Milestone 3 — HS-GRAB torch
- [x] Implement `GRABConfig`.
- [x] Implement memory scoring and retrieval.
- [x] Implement anchor selection.
- [x] Implement single-step HS-GRAB.
- [x] Implement recurrent HS-GRAB with shared parameters.
- [x] Implement gated residual update.
- [x] Emit metrics dictionary.

## Milestone 4 — CS-GRAB torch
- [x] Implement centered logits update.
- [x] Support entropy regularization.
- [x] Support load-balance regularization.
- [x] Support temperature sharpening.
- [x] Emit metrics dictionary.

## Milestone 5 — Hybrid torch
- [x] Implement `HybridGRAB` by composing CS-GRAB and HS-GRAB.
- [x] Add configurable candidate selection path.
- [x] Add smoke tests.

## Milestone 6 — JAX parity
- [x] Port normalization and Householder utilities.
- [x] Port HS-GRAB.
- [x] Port CS-GRAB.
- [x] Port HybridGRAB.
- [x] Add cross-framework smoke comparison.

## Milestone 7 — demos and instrumentation
- [x] Add a synthetic retrieval-with-distractors demo.
- [x] Add a synthetic routing-sharpening demo.
- [x] Save metrics in machine-readable form.

## Milestone 8 — polish
- [x] Improve docstrings.
- [x] Verify shapes and error messages.
- [x] Ensure config serialization works.
- [x] Final pass against `TEST_PLAN.md`.
