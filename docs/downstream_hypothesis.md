# Downstream Hypothesis Workflow

The synthetic hypothesis study is useful for controlled checks, but downstream evaluation needs exported task tensors from the real model pipeline.

## What To Export

Export one JSON or YAML file per evaluation case in the same format accepted by the torch experiment runner.

Common keys:

- `x`
- `memory`
- `mask`
- `memory_mask`
- `labels`
- `target`
- `base_logits`
- `mark_signal`

Use only the keys that apply to the module under test:

- `hs`: `x`, `memory`, optional `mask`, `memory_mask`, `labels`, `target`
- `cs`: `base_logits`, `mark_signal`, optional `mask`, `labels`
- `hybrid`: `x`, `memory`, `base_logits`, `mark_signal`, optional `mask`, `memory_mask`, `labels`, `target`

## Manifest Format

Use [downstream_hypothesis_template.yaml](F:/_codex/AMPAMP/configs/downstream_hypothesis_template.yaml) as the starting point.

Fields:

- `module`: `hs`, `cs`, or `hybrid`
- `config_path`: GRAB config JSON or YAML, resolved relative to the manifest file
- `baseline_variant`: optional override for the comparison baseline
- `primary_metric`: optional override for the metric used in the pass/fail summary
- `goal`: optional `maximize` or `minimize`
- `cases`: list of named input files, each resolved relative to the manifest file

## Defaults

If you omit them, the runner chooses:

- `hs`: baseline `softmax_retrieval`
- `cs`: baseline `softmax_baseline`
- `hybrid`: baseline `softmax_retrieval`

Primary metric defaults are inferred from the available labels or targets:

- retrieval-style modules prefer `class_nll_mean`, then `class_ece_mean`, then `class_accuracy_mean`
- routing-style modules prefer `class_nll_mean`, then `class_ece_mean`, then `class_accuracy_mean`

The older `output_target_cosine_mean`, `target_mass_mean`, and `target_accuracy_mean` summaries are still emitted, but the default real-data hypothesis is now stricter than the original synthetic-style cosine check.

## Running It

```bash
python scripts/run_grab_downstream_hypothesis.py --manifest path/to/manifest.yaml --output-json reports/downstream.json --output-markdown reports/downstream.md
```

## Interpreting The Report

The report includes:

- per-case module and baseline values
- positive-is-better improvement deltas
- an aggregate improvement summary across all cases
- variant-level metric aggregates

Use this as the first downstream gate. If the module does not beat the chosen baseline consistently here, it is usually too early to move on to a larger training or deployment study.
