# Metrics Guide

GRAB exposes a fairly rich metrics surface. This page explains the most useful signals and how to read them.

## Entropy

Metric names:

- `coeff_entropy`
- `cs_coeff_entropy`

Interpretation:

- lower entropy means routing is sharper
- higher entropy means routing is more diffuse

Use it when:

- comparing `CSGRAB` or `HybridGRAB` against a plain softmax baseline
- checking whether lower temperature actually sharpens routing

Warning sign:

- entropy dropping too fast while router load becomes highly skewed can indicate collapse rather than healthy sharpening

## Classification Metrics

Metric names:

- `class_accuracy_mean`
- `class_nll_mean`
- `class_brier_mean`
- `class_ece_mean`
- `class_top1_margin_mean`
- `class_selective_accuracy_at_80_coverage`
- `class_selective_risk_at_80_coverage`

Interpretation:

- `class_nll_mean` is the strongest default first-pass metric for real-data studies because it rewards correct confident predictions and penalizes overconfident mistakes
- `class_brier_mean` and `class_ece_mean` help separate useful sharpening from simple overconfidence
- `class_top1_margin_mean` shows how decisively the model prefers its top class over the runner-up
- the selective metrics tell you whether the most-confident subset is actually safer or just louder

Use them when:

- comparing `HSGRAB` or `HybridGRAB` against `softmax_retrieval`
- checking whether `CSGRAB` lowers uncertainty in a helpful way rather than just collapsing entropy
- deciding whether a gain is really about accuracy, calibration, or abstention-style confidence ranking

## Retrieval Metrics

Metric names:

- `ndcg_at_k`
- `recall_at_k`
- `mrr_at_k`
- `candidate_pool_hit_rate`
- `candidate_pool_recall_mean`

Interpretation:

- `ndcg_at_k` is the best primary signal for graded retrieval relevance
- `recall_at_k` shows whether relevant documents are making it into the visible top of the list
- `mrr_at_k` is sensitive to how early the first relevant document appears
- the candidate-pool diagnostics tell you whether the first-stage dense retriever already discarded the evidence before GRAB had a chance to help

Use them when:

- evaluating the Hugging Face retrieval workflow
- deciding whether a failure is a reranking problem or a candidate-generation problem
- comparing GRAB against a plain dense retriever on BEIR-style tasks

## Cosine Delta

Metric names:

- `cosine_delta`
- `hs_cosine_delta`

Interpretation:

- positive values mean the updated hidden state became more aligned with the retrieved direction
- negative values mean the update moved away from the retrieved direction

Use it when:

- evaluating `HSGRAB`
- checking whether `HybridGRAB` is actually using the sharpened retrieval in a helpful way

Important nuance:

- a small or negative cosine delta is not automatically a bug; the anchor choice and gate can intentionally moderate or redirect the update

## Router Load

Metric names:

- `router_load`
- `cs_router_load`

Interpretation:

- router load is the average coefficient mass assigned to each memory or expert across valid sequence positions
- perfectly uniform load is not always the goal, but extreme skew can be a warning sign

Use it when:

- enabling `use_load_balance_reg`
- checking whether a very sharp router is over-using one memory entry

Rule of thumb:

- compare router load with and without load-balance regularization rather than chasing a single universal target

## Top-k Mass

Metric names:

- `top_k_mass`
- `cs_top_k_mass`

Interpretation:

- higher top-k mass means more coefficient mass is concentrated in the strongest candidates

Use it when:

- comparing `CSGRAB` to softmax
- checking whether sharpening is happening without looking only at entropy

## Retrieval Norm

Metric names:

- `retrieval_norm`
- `hybrid_retrieval_norm`

Interpretation:

- this is the norm of the weighted memory combination before the final normalization step
- very small values usually mean the retrieved direction is weak, cancelled out, or fully masked

Use it when:

- debugging masked-memory behavior
- checking whether Hybrid retrieval is producing a meaningful vector before HS updates

## Skipped Reflection Counts

Metric names:

- `skipped_mark`
- `skipped_mix`
- `num_skipped_mark`
- `num_skipped_mix`

Interpretation:

- these indicate degenerate Householder directions that were safely skipped
- occasional skips are expected when vectors nearly coincide

Use it when:

- validating numerical stability
- understanding why an HS or Hybrid step acted more like a gated residual than a strong reflection update

## Regularizer Gradient Norms

Metric names:

- `regularizer_grad_norm`
- `entropy_grad_norm`
- `load_balance_grad_norm`
- `l2_grad_norm`

Interpretation:

- these show how much each explicit regularizer is contributing to the recurrent CS update

Use it when:

- tuning entropy versus load-balance weights
- checking whether one regularizer is dominating the update

## Optimizer Diagnostics

Metric names in toy training reports:

- `pre_clip_grad_norm`
- `clipped_grad_norm`
- `clip_fraction`
- `was_clipped`
- `parameter_norm`
- `post_step_parameter_norm`
- `update_norm`
- `update_to_parameter_ratio`
- `gradient_finite_fraction`
- `parameters_with_grad_fraction`

Interpretation:

- `pre_clip_grad_norm` shows the raw global gradient norm before clipping
- `clipped_grad_norm` shows the post-clipping norm actually passed to the optimizer step
- `clip_fraction` near `1` means little or no clipping; smaller values mean the step was constrained
- `update_norm` and `update_to_parameter_ratio` show how large the optimizer step was relative to current parameter scale
- `gradient_finite_fraction` should stay at `1.0` in healthy runs

Use it when:

- diagnosing unstable optimization
- checking whether clipping is constantly active
- comparing aggressive versus conservative learning-rate settings
- seeing whether a model is making vanishingly small updates despite non-trivial loss

## Healthy Reading Patterns

- `coeff_entropy` down, `top_k_mass` up, and router load only modestly more skewed: usually a healthy sharpening pattern
- `hs_cosine_delta` up and output norms stable near 1: usually a healthy HS update pattern
- `hybrid_retrieval_norm` staying comfortably above zero while target mass rises: usually a healthy Hybrid pattern

## Red Flags

- entropy collapsing while one router-load entry absorbs almost all mass
- repeated near-zero retrieval norms on unmasked tokens
- large regularizer gradient norms with little quality improvement
- frequent skipped reflections combined with no improvement in cosine or target mass

## No Single Golden Threshold

These metrics are most useful comparatively:

- versus a baseline
- versus a previous checkpoint
- versus an ablation with one regularizer or recurrence setting changed

GRAB is intentionally instrumented so you can reason about the direction of change, not because one fixed threshold defines success on every task.
