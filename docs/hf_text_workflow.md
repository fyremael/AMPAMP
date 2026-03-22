# Hugging Face Text Workflow

This workflow lets us test the GRAB hypothesis on legitimate text classification data without hand-exporting tensors first.

## What It Does

1. Load a labeled text classification dataset with Hugging Face `datasets`
2. Encode texts with either:
   - a deterministic hashed bag-of-words encoder
   - a Hugging Face transformer encoder
3. Build one normalized prototype memory per class from the training split
4. Evaluate `HSGRAB`, `CSGRAB`, or `HybridGRAB` on one or more evaluation splits
5. Compare against simple prototype baselines using the shared downstream report format

## Why This Is Legitimate

The labels are used to build class prototypes from the training split and to evaluate the held-out split. They are not injected into the GRAB update path at evaluation time.

For `CSGRAB` and `HybridGRAB`, the default mark signal is the similarity-derived score itself:

- `base_logits = beta * x @ memory^T`
- `mark_signal = base_logits`

That follows the spec's allowed "similarity score" mark path and avoids test-label leakage.

## Default Hypotheses

- `hs`: lower `class_nll_mean` versus `softmax_retrieval`
- `hybrid`: lower `class_nll_mean` versus `softmax_retrieval`
- `cs`: lower `class_nll_mean` versus `softmax_baseline`

## Quickstart

```bash
python scripts/run_grab_hf_text_hypothesis.py --module hybrid --dataset ag_news --eval-splits test --max-train-examples 20000 --max-eval-examples 4000 --encoder hash
```

## Choosing The Metric

The runner defaults to a conservative primary metric:

- retrieval-style modules: `class_nll_mean`
- `CSGRAB`: `class_nll_mean`

The reports also emit a broader classification view when labels are available:

- `class_accuracy_mean`
- `class_brier_mean`
- `class_ece_mean`
- `class_top1_margin_mean`
- `class_selective_accuracy_at_80_coverage`
- `class_selective_risk_at_80_coverage`

You can override that when the hypothesis is really about sharpening rather than cross-entropy:

```bash
python scripts/run_grab_hf_text_hypothesis.py --module cs --dataset ag_news --primary-metric target_mass_mean --baseline-variant softmax_baseline --goal maximize
```

## Encoder Choice

`hash`:

- fast
- deterministic
- no model download
- good default for the first pass

`transformer`:

- stronger text representation
- slower
- downloads model weights if not cached already

## Notes

- `config` is optional; when omitted, the runner builds a conservative GRAB config matched to the dataset's feature dimension and class count.
- `max_train_examples` and `max_eval_examples` keep early experiments cheap and reproducible.
- evaluation splits are treated as separate downstream cases in the final report.
