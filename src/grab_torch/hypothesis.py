from __future__ import annotations

from collections import Counter
from math import sqrt
from typing import Any, Iterable, Mapping

from .ablations import run_torch_ablation_suite
from .benchmarks import run_torch_benchmark_suite


def _summarize_numeric(values: Iterable[float]) -> dict[str, int | float]:
    """Summarize a numeric sample with simple deterministic statistics."""

    sample = [float(value) for value in values]
    if not sample:
        raise ValueError("expected at least one numeric value to summarize.")
    mean = sum(sample) / len(sample)
    variance = sum((value - mean) ** 2 for value in sample) / len(sample)
    return {
        "count": len(sample),
        "mean": float(mean),
        "std": float(sqrt(variance)),
        "min": float(min(sample)),
        "max": float(max(sample)),
    }


def _validate_hypothesis_inputs(
    *,
    seeds: Iterable[int],
    retrieval_batch_size: int,
    routing_batch_size: int,
    routing_seq_len: int,
    hidden_dim: int,
    num_memories: int,
    warmup: int,
    repeats: int,
) -> tuple[int, ...]:
    """Validate multi-seed hypothesis inputs before running the study."""

    seed_tuple = tuple(int(seed) for seed in seeds)
    if not seed_tuple:
        raise ValueError("seeds must contain at least one integer seed.")
    if retrieval_batch_size <= 0:
        raise ValueError("retrieval_batch_size must be positive.")
    if routing_batch_size <= 0:
        raise ValueError("routing_batch_size must be positive.")
    if routing_seq_len <= 1:
        raise ValueError("routing_seq_len must be at least 2.")
    if hidden_dim <= 0:
        raise ValueError("hidden_dim must be positive.")
    if num_memories <= 1:
        raise ValueError("num_memories must be at least 2.")
    if warmup < 0:
        raise ValueError("warmup must be non-negative.")
    if repeats <= 0:
        raise ValueError("repeats must be positive.")
    return seed_tuple


def _aggregate_variant_metrics(
    runs: Iterable[Mapping[str, Any]],
    *,
    section: str,
    allowed_metrics: set[str],
) -> dict[str, dict[str, dict[str, int | float]]]:
    """Aggregate numeric benchmark metrics across repeated runs."""

    aggregated: dict[str, dict[str, list[float]]] = {}
    for run in runs:
        variants = run[section]["variants"]
        for variant_name, metrics in variants.items():
            variant_bucket = aggregated.setdefault(variant_name, {})
            for metric_name, value in metrics.items():
                if metric_name not in allowed_metrics:
                    continue
                if value is None or isinstance(value, bool):
                    continue
                if isinstance(value, (int, float)):
                    metric_bucket = variant_bucket.setdefault(metric_name, [])
                    metric_bucket.append(float(value))

    return {
        variant_name: {
            metric_name: _summarize_numeric(values)
            for metric_name, values in metric_buckets.items()
        }
        for variant_name, metric_buckets in aggregated.items()
    }


def _aggregate_choice_counts(runs: Iterable[Mapping[str, Any]], key: str) -> dict[str, int]:
    """Count how often each ablation summary choice wins across seeds."""

    counter = Counter(str(run["summary"][key]) for run in runs)
    return dict(sorted(counter.items()))


def _paired_delta_summary(
    runs: Iterable[Mapping[str, Any]],
    *,
    section: str,
    left_variant: str,
    right_variant: str,
    metric: str,
) -> dict[str, int | float]:
    """Summarize a paired metric delta across seeds."""

    deltas = []
    for run in runs:
        left = float(run[section]["variants"][left_variant][metric])
        right = float(run[section]["variants"][right_variant][metric])
        deltas.append(left - right)
    return _summarize_numeric(deltas)


def run_torch_hypothesis_suite(
    *,
    seeds: Iterable[int] = (404, 405, 406, 407, 408),
    retrieval_batch_size: int = 64,
    routing_batch_size: int = 8,
    routing_seq_len: int = 6,
    hidden_dim: int = 8,
    num_memories: int = 9,
    warmup: int = 0,
    repeats: int = 1,
    recurrence_depths: Iterable[int] = (1, 2, 4),
    multi_head_choices: Iterable[int] = (1, 2, 4),
) -> dict[str, Any]:
    """Run the first multi-seed torch hypothesis study on synthetic GRAB tasks."""

    seed_tuple = _validate_hypothesis_inputs(
        seeds=seeds,
        retrieval_batch_size=retrieval_batch_size,
        routing_batch_size=routing_batch_size,
        routing_seq_len=routing_seq_len,
        hidden_dim=hidden_dim,
        num_memories=num_memories,
        warmup=warmup,
        repeats=repeats,
    )

    benchmark_runs = [
        run_torch_benchmark_suite(
            seed=seed,
            retrieval_batch_size=retrieval_batch_size,
            routing_batch_size=routing_batch_size,
            routing_seq_len=routing_seq_len,
            hidden_dim=hidden_dim,
            num_memories=num_memories,
            warmup=warmup,
            repeats=repeats,
        )
        for seed in seed_tuple
    ]
    ablation_runs = [
        run_torch_ablation_suite(
            seed=seed,
            retrieval_batch_size=retrieval_batch_size,
            routing_batch_size=routing_batch_size,
            routing_seq_len=routing_seq_len,
            hidden_dim=hidden_dim,
            num_memories=num_memories,
            recurrence_depths=recurrence_depths,
            multi_head_choices=multi_head_choices,
        )
        for seed in seed_tuple
    ]

    retrieval_metrics = _aggregate_variant_metrics(
        benchmark_runs,
        section="retrieval",
        allowed_metrics={
            "output_cosine_mean",
            "target_mass_mean",
            "target_accuracy_mean",
            "cosine_gain_vs_no_op",
        },
    )
    routing_metrics = _aggregate_variant_metrics(
        benchmark_runs,
        section="routing",
        allowed_metrics={
            "entropy_mean",
            "top1_mass_mean",
            "target_mass_mean",
            "target_accuracy_mean",
            "entropy_shift_vs_softmax",
            "top1_mass_shift_vs_softmax",
        },
    )

    retrieval_checks = {
        "softmax_vs_no_op_cosine_gain": _paired_delta_summary(
            benchmark_runs,
            section="retrieval",
            left_variant="softmax_retrieval",
            right_variant="no_op",
            metric="output_cosine_mean",
        ),
        "hs_vs_no_op_cosine_gain": _paired_delta_summary(
            benchmark_runs,
            section="retrieval",
            left_variant="hs_grab",
            right_variant="no_op",
            metric="output_cosine_mean",
        ),
        "hybrid_vs_softmax_cosine_gain": _paired_delta_summary(
            benchmark_runs,
            section="retrieval",
            left_variant="hybrid_grab",
            right_variant="softmax_retrieval",
            metric="output_cosine_mean",
        ),
        "hybrid_vs_softmax_target_mass_gain": _paired_delta_summary(
            benchmark_runs,
            section="retrieval",
            left_variant="hybrid_grab",
            right_variant="softmax_retrieval",
            metric="target_mass_mean",
        ),
    }
    routing_checks = {
        "entropy_reduction_vs_softmax": _paired_delta_summary(
            benchmark_runs,
            section="routing",
            left_variant="softmax_baseline",
            right_variant="cs_grab",
            metric="entropy_mean",
        ),
        "top1_mass_gain_vs_softmax": _paired_delta_summary(
            benchmark_runs,
            section="routing",
            left_variant="cs_grab",
            right_variant="softmax_baseline",
            metric="top1_mass_mean",
        ),
        "target_accuracy_gain_vs_softmax": _paired_delta_summary(
            benchmark_runs,
            section="routing",
            left_variant="cs_grab",
            right_variant="softmax_baseline",
            metric="target_accuracy_mean",
        ),
    }

    hypotheses = {
        "retrieval_improves_with_grab": {
            "description": "GRAB retrieval variants outperform the no-op and plain softmax baselines on the distractor task.",
            "passed": all(summary["min"] > 0.0 for summary in retrieval_checks.values()),
            "checks": retrieval_checks,
        },
        "routing_sharpens_with_cs_grab": {
            "description": "CSGRAB produces sharper and more accurate routing than the plain softmax baseline.",
            "passed": all(summary["min"] > 0.0 for summary in routing_checks.values()),
            "checks": routing_checks,
        },
    }

    ablation_summary = {
        "best_iterative_variant_counts": _aggregate_choice_counts(ablation_runs, "best_iterative_variant"),
        "best_multi_head_setting_counts": _aggregate_choice_counts(ablation_runs, "best_multi_head_setting"),
        "sharpest_routing_variant_counts": _aggregate_choice_counts(ablation_runs, "sharpest_routing_variant"),
    }

    return {
        "metadata": {
            "backend": "torch",
            "study": "first_synthetic_hypothesis",
            "seeds": list(seed_tuple),
        },
        "settings": {
            "retrieval_batch_size": retrieval_batch_size,
            "routing_batch_size": routing_batch_size,
            "routing_seq_len": routing_seq_len,
            "hidden_dim": hidden_dim,
            "num_memories": num_memories,
            "warmup": warmup,
            "repeats": repeats,
            "recurrence_depths": list(recurrence_depths),
            "multi_head_choices": list(multi_head_choices),
        },
        "hypotheses": hypotheses,
        "retrieval": {
            "aggregates": retrieval_metrics,
        },
        "routing": {
            "aggregates": routing_metrics,
        },
        "ablations": ablation_summary,
        "summary": {
            "all_primary_hypotheses_passed": all(
                bool(hypothesis["passed"]) for hypothesis in hypotheses.values()
            ),
        },
    }


def _format_mean_std(summary: Mapping[str, int | float] | None) -> str:
    """Format a mean and standard deviation pair for Markdown tables."""

    if summary is None:
        return "-"
    return f"{summary['mean']:.4f} +/- {summary['std']:.4f}"


def _format_check_summary(summary: Mapping[str, int | float]) -> str:
    """Format the key parts of a paired-delta summary for Markdown output."""

    return "mean {mean:.4f}, min {min:.4f}, max {max:.4f}".format(
        mean=summary["mean"],
        min=summary["min"],
        max=summary["max"],
    )


def render_hypothesis_markdown(report: Mapping[str, Any]) -> str:
    """Render a compact Markdown report for the first synthetic hypothesis study."""

    lines = [
        "# GRAB Hypothesis Report",
        "",
        "Backend: `torch`",
        "",
        "## Primary Checks",
        "",
        "| Hypothesis | Status | Evidence |",
        "| --- | --- | --- |",
    ]
    for name, hypothesis in report["hypotheses"].items():
        evidence = "; ".join(
            f"{check_name}: {_format_check_summary(check_summary)}"
            for check_name, check_summary in hypothesis["checks"].items()
        )
        lines.append(
            "| {name} | {status} | {evidence} |".format(
                name=name,
                status="PASS" if hypothesis["passed"] else "FAIL",
                evidence=evidence,
            )
        )

    lines.extend(
        [
            "",
            "## Retrieval Aggregates",
            "",
            "| Variant | Output cosine | Target mass | Target accuracy |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for name, metrics in report["retrieval"]["aggregates"].items():
        lines.append(
            "| {name} | {cosine} | {target_mass} | {target_accuracy} |".format(
                name=name,
                cosine=_format_mean_std(metrics.get("output_cosine_mean")),
                target_mass=_format_mean_std(metrics.get("target_mass_mean")),
                target_accuracy=_format_mean_std(metrics.get("target_accuracy_mean")),
            )
        )

    lines.extend(
        [
            "",
            "## Routing Aggregates",
            "",
            "| Variant | Entropy | Top1 mass | Target accuracy |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for name, metrics in report["routing"]["aggregates"].items():
        lines.append(
            "| {name} | {entropy} | {top1} | {target_accuracy} |".format(
                name=name,
                entropy=_format_mean_std(metrics.get("entropy_mean")),
                top1=_format_mean_std(metrics.get("top1_mass_mean")),
                target_accuracy=_format_mean_std(metrics.get("target_accuracy_mean")),
            )
        )

    lines.extend(
        [
            "",
            "## Ablation Preference Counts",
            "",
            f"- Best iterative variant counts: `{report['ablations']['best_iterative_variant_counts']}`",
            f"- Best multi-head setting counts: `{report['ablations']['best_multi_head_setting_counts']}`",
            f"- Sharpest routing variant counts: `{report['ablations']['sharpest_routing_variant_counts']}`",
            "",
            "This report focuses on deterministic quality metrics across seeds rather than runtime.",
        ]
    )
    return "\n".join(lines) + "\n"


__all__ = ["render_hypothesis_markdown", "run_torch_hypothesis_suite"]
