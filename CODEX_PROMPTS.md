# CODEX_PROMPTS.md

## Prompt 1 — Implement Householder core
Read `SPEC.md`, `TASKS.md`, and `TEST_PLAN.md`. Implement the shared normalization and Householder utilities in both torch and jax, starting with torch. Do not materialize full `D x D` reflection matrices in the hot path. Add focused tests for norm preservation, involution, degenerate-direction handling, and vectorized batching.

## Prompt 2 — Implement HS-GRAB torch
Implement `GRABConfig`, `HSGRAB`, and retrieval helpers in `src/grab_torch`. Follow `SPEC.md` exactly for shapes, gating, recurrence, anchor handling, metrics, and degenerate-direction policy. Add tests covering shapes, recurrent mode, mask support, and basic retrieval improvement on a synthetic case.

## Prompt 3 — Implement CS-GRAB torch
Implement `CSGRAB` with centered logits updates, temperature sharpening, entropy regularization, and load-balance regularization. Add tests for simplex validity, entropy behavior, and routing sharpening.

## Prompt 4 — Implement HybridGRAB torch
Compose the existing modules into `HybridGRAB`. Add a synthetic retrieval-with-distractors test and ensure metrics are merged sensibly.

## Prompt 5 — Port to JAX
Port the stabilized torch behavior to `src/grab_jax`. Use clean functional style. Add parity smoke tests versus torch on seeded toy inputs.

## Prompt 6 — Final verification
Run through every item in `TEST_PLAN.md`. Fix any failures. Improve docstrings and error messages. Summarize implementation choices that differ from defaults in `docs/implementation_notes.md`.
