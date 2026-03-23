# GRAB

Reference implementations of the **Grover-Style Retrieval Amplification Block (GRAB)** family for PyTorch and JAX.

The repo is centered on three modules:

- `HS-GRAB`: hyperspherical retrieval amplification with paired Householder reflections.
- `CS-GRAB`: coefficient-space routing/logit sharpening with explicit regularizer gradients.
- `HybridGRAB`: coefficient sharpening followed by hyperspherical state updates.

The implementation prioritizes shape safety, numerical stability, deterministic tests, and machine-readable instrumentation.

## Repository layout

- `SPEC.md`: mathematical contract and API expectations.
- `TASKS.md`: milestone checklist.
- `TEST_PLAN.md`: required verification matrix.
- `configs/smoke.yaml`: minimal example config values.
- `configs/runner_torch.yaml`: torch-first experiment runner config.
- `src/grab_torch`: torch implementation.
- `src/grab_jax`: jax implementation.
- `scripts`: runnable synthetic demos.
- `docs/implementation_notes.md`: conservative choices that differ from the most direct spec defaults.
- `docs/grab_family_guide.md`: conceptual guide to what GRAB, HS, CS, and Hybrid actually are.
- `docs/integration_guide.md`: torch and jax call-pattern guide.
- `docs/shape_mask_cookbook.md`: accepted shapes, masks, and anchor broadcast forms.
- `docs/which_grab_variant.md`: short chooser for HS, CS, and Hybrid.
- `docs/metrics_guide.md`: interpretation guide for the most important metrics.
- `docs/research_extensions.md`: torch-first experimental phase-7 layer and ablations.

## Install

The package keeps backend dependencies optional so you can install only the runtime you need.

```bash
python -m pip install -e .
python -m pip install -e ".[dev]"
python -m pip install -e ".[runner]"
python -m pip install -e ".[torch]"
python -m pip install -e ".[jax]"
python -m pip install -e ".[hf]"
python -m pip install -e ".[hf-transformers]"
python -m pip install -e ".[torch,runner]"
python -m pip install -e ".[torch,jax,dev]"
```

## Test

```bash
python -m pytest
```

CI runs the test suite on torch-only, jax-only, and full installs, and the full job also builds distributable artifacts. The workflow lives at [`.github/workflows/ci.yml`](/F:/_codex/AMPAMP/.github/workflows/ci.yml).

## Quickstart

```python
from grab_torch import GRABConfig, HybridGRAB
import torch

config = GRABConfig(hidden_dim=8, num_memories=16, num_steps=2, gate_init=1.0)
model = HybridGRAB(config)

x = torch.randn(4, 3, 8)
memory = torch.randn(16, 8)
base_logits = torch.randn(4, 3, 16)
mark_signal = torch.randn(4, 3, 16)

hidden, coeffs, logits, metrics = model(x, memory, base_logits, mark_signal)
```

`grab_jax` mirrors the same public surface in a functional style.

## Config and metrics IO

`GRABConfig` supports JSON-friendly serialization:

```python
from grab_torch import GRABConfig

config = GRABConfig(hidden_dim=8, num_memories=16)
config.save_json("artifacts/config.json")
restored = GRABConfig.load_json("artifacts/config.json")
```

Metrics reports can be exported as JSON:

```python
from grab_torch import save_metrics_json

save_metrics_json(metrics, "artifacts/run_metrics.json", metadata={"backend": "torch"})
```

Reports use a simple top-level structure with `metrics` and optional `metadata`.

## Demos

Synthetic retrieval with distractors:

```bash
python scripts/demo_retrieval_with_distractors.py --backend torch --output reports/retrieval_torch.json
python scripts/demo_retrieval_with_distractors.py --backend jax --output reports/retrieval_jax.json
```

Synthetic routing sharpening:

```bash
python scripts/demo_routing_sharpening.py --backend torch --output reports/routing_torch.json
python scripts/demo_routing_sharpening.py --backend jax --output reports/routing_jax.json
```

Each demo prints a concise summary and writes a machine-readable JSON report when `--output` is provided.

Toy training examples:

```bash
python scripts/train_hs_grab_toy.py --output reports/train_hs_grab_toy.json
python scripts/train_cs_grab_toy.py --output reports/train_cs_grab_toy.json
python scripts/train_hybrid_grab_toy.py --output reports/train_hybrid_grab_toy.json
```

These examples are torch-first and save task history, optimizer-side traces, and before/after summary metrics. The toy training CLIs also expose `--grad-clip-max-norm` for clipping sweeps.

Benchmarks:

```bash
python scripts/benchmark_grab_torch.py --output-json reports/benchmark_torch.json --output-markdown reports/benchmark_torch.md
```

The benchmark suite is currently torch-first. It compares no-op, plain softmax, `HSGRAB`, `CSGRAB`, and `HybridGRAB` on seeded synthetic retrieval and routing cases, and reports runtime plus deterministic tensor-footprint proxies.

Multi-seed hypothesis study:

```bash
python scripts/run_grab_hypothesis.py --output-json reports/hypothesis.json --output-markdown reports/hypothesis.md
```

This study aggregates the synthetic retrieval and routing checks across multiple fixed seeds so you can tell whether the main quality claims are holding consistently rather than on a single lucky run.

Manifest-driven downstream hypothesis study:

```bash
python scripts/run_grab_downstream_hypothesis.py --manifest configs/downstream_hypothesis_template.yaml --output-json reports/downstream_hypothesis.json --output-markdown reports/downstream_hypothesis.md
```

This workflow is designed for real evaluation sets exported from your task pipeline in the same tensor format accepted by the experiment runner. Edit the template manifest first so each case points at a real JSON or YAML input export for that task slice.

Hugging Face text classification hypothesis study:

```bash
python scripts/run_grab_hf_text_hypothesis.py --module hybrid --dataset ag_news --eval-splits test --max-train-examples 20000 --max-eval-examples 4000 --encoder hash --output-json reports/hf_ag_news_hybrid.json --output-markdown reports/hf_ag_news_hybrid.md
```

This workflow loads a real text classification dataset through Hugging Face `datasets`, builds class-prototype memories from the training split, and measures whether GRAB improves over simple prototype baselines on the evaluation split. The default hash encoder is deterministic and lightweight; `--encoder transformer` enables Hugging Face model embeddings when you want a stronger representation.

By default, retrieval-style studies now use the stricter real-data comparison: `class_nll_mean` versus `softmax_retrieval`. `CSGRAB` defaults to `class_nll_mean` versus `softmax_baseline`. The reports also include `class_accuracy_mean`, `class_brier_mean`, `class_ece_mean`, `class_top1_margin_mean`, and selective-risk style summaries so we can tell whether a sharper router is actually helping calibration or just becoming overconfident.

If the default hypothesis metric is not the one you care about, override it directly. For example, this checks whether `CSGRAB` improves target coefficient mass instead of cross-entropy:

```bash
python scripts/run_grab_hf_text_hypothesis.py --module cs --dataset ag_news --eval-splits test --max-train-examples 12000 --max-eval-examples 2000 --encoder hash --primary-metric target_mass_mean --baseline-variant softmax_baseline --goal maximize
```

Hugging Face retrieval hypothesis study:

```bash
python scripts/run_grab_hf_retrieval_hypothesis.py --module hybrid --dataset mteb/scifact --encoder hash --candidate-pool-size 64 --output-json reports/hf_scifact_hybrid.json --output-markdown reports/hf_scifact_hybrid.md
```

This is a torch-first reranking workflow for MTEB/BEIR-style datasets exposed through Hugging Face `datasets`. It builds a dense top-k candidate pool per query, reranks that pool with GRAB, and reports `nDCG@k`, `Recall@k`, and `MRR@k` plus candidate-pool diagnostics. It is intentionally scoped to moderate corpora rather than ANN-scale retrieval.

Hugging Face supervised retrieval study:

```bash
python scripts/run_grab_hf_retrieval_supervised.py --module hybrid --dataset mteb/scifact --encoder transformer --transformer-model sentence-transformers/multi-qa-MiniLM-L6-cos-v1 --candidate-pool-size 256 --train-epochs 25 --device cuda --output-json reports/hf_scifact_hybrid_supervised.json --output-markdown reports/hf_scifact_hybrid_supervised.md
```

This workflow trains a matched learned dense reranker and a GRAB reranker on retrieval qrels, then compares them on a held-out qrels split. It is the most informative real-data retrieval path in the repo right now because it tells us whether GRAB adds value beyond a trainable dense baseline rather than only against frozen or no-op baselines.

For larger corpora, the supervised retrieval CLI also exposes `--max-dense-score-elements`. That caps the size of each dense score block and triggers chunked top-k retrieval instead of materializing a full query-by-corpus matrix.

Config-driven experiment runner:

```bash
python scripts/run_grab_torch_experiment.py --module hybrid --config configs/runner_torch.yaml --output-json reports/runner_hybrid.json --output-markdown reports/runner_hybrid.md
python scripts/run_grab_torch_experiment.py --module cs --config configs/runner_torch.yaml --demo-input routing_sharpening
```

The first version is torch-first. It loads `GRABConfig` from JSON or YAML, can either build deterministic demo inputs or load explicit input tensors from JSON or YAML, and writes machine-readable plus Markdown reports to configurable locations.

Phase-7 research extensions:

```bash
python scripts/run_grab_ablations.py --output-json reports/ablations.json --output-markdown reports/ablations.md
```

The experimental torch layer includes `MultiHeadHybridGRAB`, `ReScoredHybridGRAB`, and `adapt_memory_bank`. These are intentionally additive research tools, not replacements for the stable core modules.

## Documentation

- [Integration Guide](F:/_codex/AMPAMP/docs/integration_guide.md)
- [GRAB Family Guide](F:/_codex/AMPAMP/docs/grab_family_guide.md)
- [Shape and Mask Cookbook](F:/_codex/AMPAMP/docs/shape_mask_cookbook.md)
- [Which GRAB Variant Should I Use?](F:/_codex/AMPAMP/docs/which_grab_variant.md)
- [Metrics Guide](F:/_codex/AMPAMP/docs/metrics_guide.md)
- [Downstream Hypothesis Workflow](F:/_codex/AMPAMP/docs/downstream_hypothesis.md)
- [Hugging Face Text Workflow](F:/_codex/AMPAMP/docs/hf_text_workflow.md)
- [Hugging Face Retrieval Workflow](F:/_codex/AMPAMP/docs/hf_retrieval_workflow.md)
- [Hugging Face Supervised Retrieval Workflow](F:/_codex/AMPAMP/docs/hf_retrieval_supervised_workflow.md)
- [Research Extensions](F:/_codex/AMPAMP/docs/research_extensions.md)
- [Implementation Notes](F:/_codex/AMPAMP/docs/implementation_notes.md)

## Verification status

The current implementation covers the `TEST_PLAN.md` checklist, including:

- Householder norm preservation, involution, and two-reflection regression checks.
- HS-GRAB shape, recurrence, masking, anchor broadcasting, and degenerate-direction behavior.
- CS-GRAB simplex, centering, entropy, sharpening, load-balance, and bounded-logit stability checks.
- Hybrid retrieval-with-distractors improvement checks.
- Torch/JAX parity smoke tests.

## Roadmap

The next expansion phases are tracked in [docs/roadmap.md](F:/_codex/AMPAMP/docs/roadmap.md). Phases 1 through 7 now cover CI/productization hygiene, optional-path test hardening, torch-first training examples, a benchmark/comparison harness, a config-driven experiment runner, focused integration docs, and a torch-first experimental research layer.
