# Roadmap

This document turns the high-level expansion ideas into a phased plan that can be executed incrementally without destabilizing the current core implementation.

## Phase 1 — CI and Release Hygiene

Goal: make the current implementation easy to trust on every change.

- Add a GitHub Actions matrix for torch-only, jax-only, and full installs.
- Ensure backend-specific tests skip cleanly when an optional runtime is absent.
- Build wheel and source distributions in CI.
- Keep generated artifacts and local test scratch space out of version control.

Status: complete in this repository revision.

## Phase 2 — Deeper Coverage on Optional Paths

Goal: harden the less-used branches that are implemented but lightly exercised.

- Add targeted tests for bilinear scoring.
- Add targeted tests for MLP scoring.
- Add tests for learned anchors and learnable gates.
- Add JAX coverage for explicit optional parameter paths, not only default parity smoke tests.
- Add editable-install import smoke checks for both backends on multiple Python versions if needed.

Status: started in this repository revision with scorer, learned-anchor, and learnable-gate coverage.

## Phase 3 — End-to-End Training Examples

Goal: demonstrate that the modules work in a simple optimization loop, not just in invariant and smoke tests.

- Add a toy retrieval training script for `HSGRAB`.
- Add a toy routing sharpening training script for `CSGRAB`.
- Add a small Hybrid training example.
- Save training curves and summary metrics as JSON reports.

Status: started in this repository revision with torch-based HS, CS, and Hybrid toy training examples.

## Phase 4 — Benchmarking and Comparison

Goal: help users answer when GRAB is worth the added complexity.

- Add a benchmark harness for latency and memory use.
- Compare GRAB variants to no-op and plain softmax retrieval baselines.
- Report cosine gain, entropy shift, top-k mass shift, and runtime cost side by side.
- Generate a compact Markdown or JSON benchmark report.

Status: complete in this repository revision with a torch-first benchmark harness, report renderer, CLI script, and subprocess-backed smoke coverage.

## Phase 5 — Config-Driven Experiment Runner

Goal: make the package easier to use in repeated experiments.

- Add a CLI that loads `GRABConfig` from JSON or YAML.
- Allow selecting `HSGRAB`, `CSGRAB`, or `HybridGRAB` from the command line.
- Support loading demo inputs and writing report outputs to configurable locations.
- Keep the first version lightweight and dependency-minimal.

Status: complete in this repository revision with a torch-first runner library, JSON/YAML config loading, optional explicit input files, and CLI/report smoke coverage.

## Phase 6 — Documentation and Integration Guides

Goal: reduce onboarding friction for new users.

- Add an integration guide for torch and jax call patterns.
- Add a shape and mask cookbook with common input forms.
- Add a “which GRAB variant should I use?” comparison page.
- Add a short metrics interpretation guide for entropy, cosine delta, and router load.

Status: complete in this repository revision with dedicated integration, shape/mask, variant-selection, and metrics guide pages linked from the README.

## Phase 7 — Research Extensions

Goal: explore new capability after the productized core is stable.

- Investigate multi-head GRAB compositions.
- Explore re-scoring or re-retrieval inside Hybrid recurrent steps.
- Explore learnable memory updates or online memory adaptation.
- Add ablation scripts for regularizer choices and recurrence depth.

Status: complete in this repository revision with a torch-first experimental layer for multi-head Hybrid composition, iterative re-scoring Hybrid updates, functional memory adaptation, and ablation/report scripts.
