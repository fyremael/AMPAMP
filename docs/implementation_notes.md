# Implementation Notes

This file records conservative implementation choices that differ from the most direct reading of the defaults in `SPEC.md`.

## Coefficient-Space State Initialization

`CSGRAB` starts its recurrent logit state at zeros and accumulates centered base and mark updates:

`z_{t+1} = z_t + eta * centered(mark) + lambda_base * centered(base) - tau * grad`

This makes the first step equivalent to a centered update from a neutral prior, rather than treating `base_logits` themselves as the initial recurrent state.

## Explicit Regularizer Gradients

The spec leaves `grad_Omega(z)` abstract. The implementation uses explicit logit-space corrections for:

- entropy regularization via the softmax Jacobian applied to the entropy gradient in coefficient space,
- load-balance regularization via deviation of router load from a uniform target,
- optional L2 regularization directly on logits.

These choices are deterministic and easy to instrument, but they are one conservative realization of the abstract `Omega` term rather than the only possible one.

## Hybrid Recurrence Structure

`HybridGRAB` runs `CSGRAB` first, forms one retrieved direction from the sharpened coefficients, and then feeds that retrieved direction into `HSGRAB`.

If `num_steps > 1`, the current implementation reuses that retrieved direction across HS inner steps instead of re-running coefficient sharpening or memory scoring inside each HS step.

## Mask Handling in Hybrid Retrieval

`HybridGRAB` applies `memory_mask` after the CS coefficients are produced and renormalizes the surviving mass before forming the retrieved direction.

If every memory is masked for a token, the retrieved direction falls back to the current hidden state so the HS update becomes a safe no-op on the mark reflection path.

## JAX Parameterization

The JAX port is functional and lightweight:

- no Flax dependency,
- no hidden parameter store,
- optional learned quantities such as bilinear weights, learned anchors, MLP scorer parameters, and learned gate logits must be passed explicitly when non-default behavior is needed.

The default JAX behavior still mirrors the torch defaults for fixed-gate, dot-scoring smoke tests and parity checks.

## Optional Backend Packaging

The package keeps runtime dependencies out of the default install and exposes them as extras instead:

- `.[torch]` for the torch backend,
- `.[jax]` for the jax backend,
- `.[dev]` for the test dependency set.

This is a productization choice rather than a mathematical one, but it keeps the base install lightweight and avoids forcing both runtimes into every environment.

## Config and Metrics Artifact Format

`GRABConfig` serializes through dataclass dictionaries and JSON, and re-validates through the normal constructor path on load.

Machine-readable metrics exports use a minimal JSON payload with:

- a top-level `metrics` object,
- an optional top-level `metadata` object.

The export helpers recursively convert backend arrays and tensors into plain Python scalars and lists instead of inventing a custom binary or framework-specific report format.

## Torch-First Training Examples

The phase-3 toy training examples are torch-first rather than dual-backend examples.

That is a conservative product choice: the torch modules already expose learnable parameters directly, while the JAX port is intentionally lightweight and functional with explicit parameter passing for non-default paths.

## Parameter-Free CS Training Core

`CSGRAB` itself has no learnable parameters, so the toy CS and Hybrid training examples wrap it with small learned linear heads that produce `base_logits` and `mark_signal`.

This keeps the examples honest about how the module is intended to be used in a trainable system: `CSGRAB` sharpens and regularizes logits, while the surrounding model learns how to propose those logits.

## Torch-First Benchmark Harness

The phase-4 benchmark/comparison harness is currently torch-first rather than dual-backend.

That keeps the first benchmark layer simple and focused on practical comparisons between no-op, plain softmax retrieval, `HSGRAB`, `CSGRAB`, and `HybridGRAB`, without introducing JAX timing caveats or backend-specific benchmark orchestration in the initial version.

## Deterministic Memory Reporting Proxy

The benchmark reports do not attempt to capture allocator peak memory.

Instead they expose:

- `parameter_bytes` for module parameters,
- `output_bytes` for the nested forward outputs,
- `reported_bytes = parameter_bytes + output_bytes` as a deterministic tensor-footprint proxy.

This is a conservative productization choice. It is stable across local runs and CI, but it should be read as a relative footprint signal rather than a substitute for backend profiler measurements.

## Torch-First Experiment Runner

The phase-5 config-driven experiment runner is also torch-first.

It focuses on the existing torch modules and exposes a small library plus CLI for `HSGRAB`, `CSGRAB`, and `HybridGRAB`, instead of introducing a backend-abstract runner layer before the product-facing patterns were proven out.

## Optional YAML Support

The runner accepts JSON everywhere and YAML when `PyYAML` is available.

That keeps the base package import-safe and dependency-light, while still supporting the practical configuration format most users expect for experiment files. The project exposes `.[runner]` as the convenience extra for YAML-backed runner workflows.

## Torch-First Experimental Layer

The phase-7 research extensions are torch-first and intentionally additive.

Instead of changing the stable `HybridGRAB` behavior, the repository now exposes separate experimental wrappers:

- `MultiHeadHybridGRAB`
- `ReScoredHybridGRAB`
- `adapt_memory_bank`

That keeps the benchmarked and parity-tested core intact while still giving us room to explore more speculative behavior.

## Iterative Re-Scoring Is Experimental, Not a New Default

`ReScoredHybridGRAB` re-injects similarity scores from the current hidden state into the coefficient update at every inner step.

This is deliberately separated from the default `HybridGRAB` because the spec-compatible implementation choice for the stable path is still “CS once, then HS steps using one retrieved direction.”

## Functional Memory Adaptation

The online memory adaptation helper is functional rather than stateful.

It returns a new normalized memory bank and update metrics instead of mutating a hidden global store or attaching optimizer-like state to the core GRAB modules.

## Research Ablations Stay Lightweight

The phase-7 ablation tooling uses seeded synthetic cases rather than full end-to-end training loops.

That keeps the research reports fast, deterministic, and suitable for CI smoke coverage, while still making it easy to compare recurrence depth, regularizer choices, iterative re-scoring, and multi-head settings.

## Optimizer Trace Reporting in Toy Training

The toy training reports now capture optimizer-side diagnostics by snapshotting trainable parameters around each optimizer step.

This adds per-step traces such as gradient norms, clipping fraction, parameter norm, update norm, and update-to-parameter ratio. The choice is diagnostic-first and deliberately lightweight; it is meant for hypothesis debugging rather than low-overhead production training telemetry.

## Hugging Face Text Evaluation Defaults

The Hugging Face text workflow defaults to:

- a deterministic hashed bag-of-words encoder instead of a transformer model
- class-prototype memories built from the labeled training split
- similarity-derived `mark_signal` for `CSGRAB` and `HybridGRAB`
- `softmax_retrieval` as the default retrieval baseline for `HSGRAB` and `HybridGRAB`
- `class_nll_mean` as the default real-data hypothesis metric when class labels are available

These choices keep the first real-data hypothesis pass lightweight and avoid injecting evaluation labels into the mark path. Transformer encoding is available as an explicit opt-in when stronger text representations are worth the extra runtime and download cost.

## Additive Classification Metric Layer

The downstream and runner summaries now add explicit classification metrics instead of overloading the older routing-oriented keys.

That means:

- `target_mass_mean` and `target_accuracy_mean` remain available for backward compatibility and router-level inspection
- new `class_*` keys carry the real-data evaluation signals used for stronger comparisons, including NLL, Brier score, ECE, confidence margin, and selective risk

This keeps the earlier synthetic/report tooling stable while making the legitimate-data hypothesis tests more informative.

## Retrieval Benchmark Scope Is Reranking-First

The Hugging Face retrieval workflow is intentionally implemented as a dense first-stage retriever plus GRAB reranker.

That means:

- the current benchmark path scores the corpus densely in memory
- GRAB only reranks the top candidate pool per query
- the implementation raises when the dense score matrix would be too large instead of pretending to support ANN-scale retrieval

This is a conservative product choice. It gives us a honest retrieval benchmark for moderate corpora like `mteb/scifact` without baking in a half-finished approximate-nearest-neighbor stack.

## Supervised Retrieval Uses a Matched Learned Dense Baseline

The qrels-supervised retrieval workflow compares GRAB against a learned dense reranker with the same projection capacity, not just against the frozen first-stage retriever.

That means the question being tested is stricter: whether `HSGRAB` or `HybridGRAB` adds value beyond a trainable dense reranker, rather than whether any trainable reranker beats a frozen dense score.

## Train Pools May Inject Positives, Eval Pools Do Not

The supervised retrieval training split injects missing positive documents into the candidate pool when the frozen first-stage retriever failed to surface them.

This is a pragmatic optimization choice so the reranker can actually learn from positive evidence. The evaluation split does not inject positives, so held-out metrics still reflect realistic reranking conditions under the first-stage retriever's candidate coverage.

## Supervised Retrieval Is Candidate-Pool Finetuning

The supervised retrieval study optimizes listwise losses over a fixed candidate pool per query.

It is not full end-to-end retriever training and it is not ANN serving infrastructure. This keeps the workflow lightweight and scientifically useful for qrels-based GRAB evaluation, while leaving large-scale index and recall engineering as separate future work.

## Dense Retrieval Candidate Search Falls Back to Chunked Top-K

The Hugging Face retrieval workflows no longer require the full query-by-corpus score matrix to fit in memory.

When the full dense matrix would exceed `max_dense_score_elements`, the implementation now switches to chunked dense top-k search and only keeps the best candidate scores and indices per query. This keeps the workflow reranking-first and exact for the requested top-k cutoffs, while making larger corpora like `mteb/fiqa` practical without introducing ANN infrastructure.

## Empty Public-Corpus Rows Are Dropped

Some public Hugging Face retrieval corpora contain blank documents.

The loader now drops empty corpus rows and filters qrels against the surviving corpus ids instead of failing the entire benchmark. This is a conservative data-hygiene choice, not a modeling trick.

## Supervised Retrieval Evaluation Is Batched

The supervised retrieval evaluator now scores train and eval splits in batches.

That change is purely about scale and diagnostics. It avoids out-of-memory failures on larger qrels splits while preserving the same listwise loss and ranking metrics.

## Hybrid Supervised Retrieval Uses Residual Score Blending

Strong transformer retrieval encoders can already produce a good reranking signal before any supervised GRAB finetuning.

On FiQA, both the learned dense baseline and the old trainable Hybrid path reached their best `nDCG@10` at epoch `0` once checkpoint selection was made honest. The supervised objective was often training away from the strongest starting point rather than improving it.

The supervised `HybridGRAB` reranker now blends its GRAB score as a bounded residual correction on top of the frozen dense similarity score. The blend scalar is initialized conservatively and learned during finetuning. This keeps the strong first-stage ranking intact while still letting Hybrid add a reranking correction when it helps.

In practice this moved FiQA back into a small but reproducible win for Hybrid over the trainable dense baseline, while keeping optimizer traces clean. The current caveat is that the gain comes from a stabilized zero-shot residual blend more than from large supervised movement after epoch `0`.
