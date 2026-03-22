# AGENTS.md

## Objective
Implement the GRAB modules described in `SPEC.md` with high test coverage, clean public APIs, and minimal ambiguity. Prioritize correctness, shape safety, numerical stability, and instrumentation over premature optimization.

## Working style
- Read `SPEC.md`, `TASKS.md`, and `TEST_PLAN.md` before editing code.
- Work milestone by milestone.
- Keep diffs focused.
- Prefer small verified commits over large speculative edits.
- Do not silently change the mathematical contract in `SPEC.md`.
- If a detail is underspecified, implement the conservative option and document it.

## Ground rules
- Python 3.11+
- Type hints everywhere practical.
- Docstrings for all public classes and functions.
- No hidden global state.
- Deterministic tests with fixed seeds.
- Avoid unnecessary dependencies.

## Priorities
1. Correct HS-GRAB math and shape handling.
2. Correct CS-GRAB update semantics.
3. Stable gating, normalization, and epsilon handling.
4. Instrumentation for norms, entropies, cosine shifts, and router load.
5. PyTorch first, then JAX parity.

## Definition of done
- All required tests in `TEST_PLAN.md` pass.
- Public APIs match `SPEC.md`.
- Torch and JAX versions produce numerically similar behavior on shared smoke tests.
- Docs are updated if implementation choices differ from defaults.

## Things to watch closely
- Degenerate Householder directions when vectors nearly coincide.
- Over-sharpening in coefficient space.
- Silent norm drift.
- Shape mismatches for batched sequence inputs.
- Stability of repeated inner-loop steps.
