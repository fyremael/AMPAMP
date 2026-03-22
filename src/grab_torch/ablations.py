from __future__ import annotations

from typing import Any, Iterable, Mapping

import torch

from .benchmarks import (
    _build_retrieval_case,
    _build_routing_case,
    _retrieval_summary,
    _routing_summary,
)
from .config import GRABConfig
from .cs_grab import CSGRAB
from .experimental import MultiHeadHybridGRAB, ReScoredHybridGRAB
from .hybrid import HybridGRAB


def run_torch_ablation_suite(
    *,
    seed: int = 707,
    retrieval_batch_size: int = 48,
    routing_batch_size: int = 8,
    routing_seq_len: int = 6,
    hidden_dim: int = 8,
    num_memories: int = 9,
    recurrence_depths: Iterable[int] = (1, 2, 4),
    multi_head_choices: Iterable[int] = (1, 2, 4),
) -> dict[str, Any]:
    """Run a compact torch-first ablation suite for phase-7 research extensions."""

    recurrence_depths = tuple(recurrence_depths)
    multi_head_choices = tuple(multi_head_choices)
    if not recurrence_depths:
        raise ValueError("recurrence_depths must contain at least one depth.")
    if not multi_head_choices:
        raise ValueError("multi_head_choices must contain at least one head count.")

    retrieval_case = _build_retrieval_case(
        batch_size=retrieval_batch_size,
        hidden_dim=hidden_dim,
        num_memories=num_memories,
        seed=seed,
    )
    routing_case = _build_routing_case(
        batch_size=routing_batch_size,
        seq_len=routing_seq_len,
        num_memories=num_memories,
        seed=seed + 1,
    )

    with torch.inference_mode():
        target = retrieval_case["memory"][retrieval_case["labels"]]
        no_op_baseline = _retrieval_summary(retrieval_case["x"], target, None)
        softmax_coeffs = torch.softmax(routing_case["base_logits"], dim=-1)
        routing_baseline = _routing_summary(softmax_coeffs, routing_case["labels"], routing_case["mask"])

        routing_entries = _run_routing_regularizer_ablation(
            routing_case=routing_case,
            hidden_dim=hidden_dim,
            num_memories=num_memories,
            recurrence_depths=recurrence_depths,
            routing_baseline=routing_baseline,
        )
        iterative_entries = _run_iterative_hybrid_ablation(
            retrieval_case=retrieval_case,
            target=target,
            recurrence_depths=recurrence_depths,
            hidden_dim=hidden_dim,
            num_memories=num_memories,
            no_op_baseline=no_op_baseline,
        )
        multi_head_entries = _run_multi_head_ablation(
            retrieval_case=retrieval_case,
            target=target,
            hidden_dim=hidden_dim,
            num_memories=num_memories,
            multi_head_choices=multi_head_choices,
            no_op_baseline=no_op_baseline,
        )

    return {
        "metadata": {
            "backend": "torch",
            "seed": seed,
        },
        "routing_regularizer_ablation": {
            "baseline": routing_baseline,
            "entries": routing_entries,
        },
        "iterative_hybrid_ablation": {
            "baseline": no_op_baseline,
            "entries": iterative_entries,
        },
        "multi_head_ablation": {
            "baseline": no_op_baseline,
            "entries": multi_head_entries,
        },
        "summary": {
            "best_iterative_variant": max(
                iterative_entries,
                key=lambda entry: entry["output_cosine_mean"],
            )["name"],
            "best_multi_head_setting": max(
                multi_head_entries,
                key=lambda entry: entry["output_cosine_mean"],
            )["name"],
            "sharpest_routing_variant": min(
                routing_entries,
                key=lambda entry: entry["entropy_mean"],
            )["name"],
        },
    }


def render_ablation_markdown(report: Mapping[str, Any]) -> str:
    """Render a compact Markdown summary for an ablation report."""

    lines = [
        "# GRAB Ablation Report",
        "",
        "Backend: `torch`",
        "",
        "## Routing Regularizer Ablation",
        "",
        "| Variant | Depth | Entropy | Entropy shift | Top1 mass | Target mass | Target acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for entry in report["routing_regularizer_ablation"]["entries"]:
        lines.append(
            "| {name} | {depth} | {entropy:.4f} | {entropy_shift:.4f} | {top1:.4f} | {target_mass:.4f} | {target_acc:.4f} |".format(
                name=entry["name"],
                depth=entry["depth"],
                entropy=entry["entropy_mean"],
                entropy_shift=entry["entropy_shift_vs_softmax"],
                top1=entry["top1_mass_mean"],
                target_mass=entry["target_mass_mean"],
                target_acc=entry["target_accuracy_mean"],
            )
        )

    lines.extend(
        [
            "",
            "## Iterative Hybrid Ablation",
            "",
            "| Variant | Depth | Cosine | Gain vs no-op | Target mass | Target acc |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for entry in report["iterative_hybrid_ablation"]["entries"]:
        lines.append(
            "| {name} | {depth} | {cosine:.4f} | {gain:.4f} | {target_mass:.4f} | {target_acc:.4f} |".format(
                name=entry["name"],
                depth=entry["depth"],
                cosine=entry["output_cosine_mean"],
                gain=entry["cosine_gain_vs_no_op"],
                target_mass=entry["target_mass_mean"],
                target_acc=entry["target_accuracy_mean"],
            )
        )

    lines.extend(
        [
            "",
            "## Multi-Head Hybrid Ablation",
            "",
            "| Variant | Heads | Cosine | Gain vs no-op | Target mass | Head diversity |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for entry in report["multi_head_ablation"]["entries"]:
        lines.append(
            "| {name} | {num_heads} | {cosine:.4f} | {gain:.4f} | {target_mass:.4f} | {diversity:.4f} |".format(
                name=entry["name"],
                num_heads=entry["num_heads"],
                cosine=entry["output_cosine_mean"],
                gain=entry["cosine_gain_vs_no_op"],
                target_mass=entry["target_mass_mean"],
                diversity=entry["head_diversity_mean"],
            )
        )

    lines.extend(
        [
            "",
            "## Summary",
            "",
            f"- Sharpest routing variant: `{report['summary']['sharpest_routing_variant']}`",
            f"- Best iterative variant: `{report['summary']['best_iterative_variant']}`",
            f"- Best multi-head setting: `{report['summary']['best_multi_head_setting']}`",
        ]
    )
    return "\n".join(lines) + "\n"


def _run_routing_regularizer_ablation(
    *,
    routing_case: Mapping[str, torch.Tensor],
    hidden_dim: int,
    num_memories: int,
    recurrence_depths: tuple[int, ...],
    routing_baseline: Mapping[str, float],
) -> list[dict[str, float | int | str]]:
    """Evaluate routing regularizer choices across recurrence depths."""

    entries: list[dict[str, float | int | str]] = []
    regularizer_settings = [
        ("none", False, 0.0, False, 0.0),
        ("entropy_only", True, 0.5, False, 0.0),
        ("load_balance_only", False, 0.0, True, 1.0),
        ("entropy_and_load_balance", True, 0.5, True, 1.0),
    ]
    for depth in recurrence_depths:
        for name, use_entropy, entropy_weight, use_load, load_weight in regularizer_settings:
            model = CSGRAB(
                GRABConfig(
                    hidden_dim=max(hidden_dim, num_memories),
                    num_memories=num_memories,
                    num_steps=depth,
                    eta=1.0,
                    lambda_base=1.0,
                    tau=1.5,
                    temperature=0.75,
                    use_entropy_reg=use_entropy,
                    entropy_reg_weight=entropy_weight,
                    use_load_balance_reg=use_load,
                    load_balance_reg_weight=load_weight,
                    metrics_top_k=1,
                )
            )
            model.eval()
            coeffs, _, _ = model(
                routing_case["base_logits"],
                routing_case["mark_signal"],
                mask=routing_case["mask"],
            )
            summary = _routing_summary(coeffs, routing_case["labels"], routing_case["mask"])
            entries.append(
                {
                    "name": name,
                    "depth": depth,
                    **summary,
                    "entropy_shift_vs_softmax": float(summary["entropy_mean"] - routing_baseline["entropy_mean"]),
                    "top1_mass_shift_vs_softmax": float(summary["top1_mass_mean"] - routing_baseline["top1_mass_mean"]),
                }
            )
    return entries


def _run_iterative_hybrid_ablation(
    *,
    retrieval_case: Mapping[str, torch.Tensor],
    target: torch.Tensor,
    recurrence_depths: tuple[int, ...],
    hidden_dim: int,
    num_memories: int,
    no_op_baseline: Mapping[str, float | None],
) -> list[dict[str, float | int | str]]:
    """Compare default HybridGRAB to iterative re-scoring HybridGRAB."""

    entries: list[dict[str, float | int | str]] = []
    for depth in recurrence_depths:
        base_config = GRABConfig(
            hidden_dim=hidden_dim,
            num_memories=num_memories,
            num_steps=depth,
            eta=1.0,
            lambda_base=1.0,
            tau=0.25,
            temperature=0.35,
            gate_init=0.5,
            anchor_mode="sequence_mean",
            metrics_top_k=1,
        )
        variants = [
            ("hybrid", HybridGRAB(base_config)),
            ("rescored_hybrid", ReScoredHybridGRAB(base_config, rescore_weight=1.0)),
        ]
        for name, model in variants:
            model.eval()
            hidden, coeffs, _, _ = model(
                retrieval_case["x"],
                retrieval_case["memory"],
                retrieval_case["base_logits"],
                retrieval_case["mark_signal"],
            )
            summary = _retrieval_summary(hidden, target, coeffs)
            entries.append(
                {
                    "name": name,
                    "depth": depth,
                    **summary,
                    "cosine_gain_vs_no_op": float(summary["output_cosine_mean"] - no_op_baseline["output_cosine_mean"]),
                }
            )
    return entries


def _run_multi_head_ablation(
    *,
    retrieval_case: Mapping[str, torch.Tensor],
    target: torch.Tensor,
    hidden_dim: int,
    num_memories: int,
    multi_head_choices: tuple[int, ...],
    no_op_baseline: Mapping[str, float | None],
) -> list[dict[str, float | int | str]]:
    """Evaluate experimental multi-head HybridGRAB settings."""

    entries: list[dict[str, float | int | str]] = []
    config = GRABConfig(
        hidden_dim=hidden_dim,
        num_memories=num_memories,
        num_steps=2,
        eta=1.0,
        lambda_base=1.0,
        tau=0.25,
        temperature=0.35,
        gate_init=0.25,
        learnable_gate=True,
        anchor_mode="learned",
        metrics_top_k=1,
    )
    for num_heads in multi_head_choices:
        model = MultiHeadHybridGRAB(
            config,
            num_heads=num_heads,
            parameter_jitter_std=0.05 if num_heads > 1 else 0.0,
            jitter_seed=17,
        )
        model.eval()
        hidden, coeffs, _, metrics = model(
            retrieval_case["x"],
            retrieval_case["memory"],
            retrieval_case["base_logits"],
            retrieval_case["mark_signal"],
        )
        summary = _retrieval_summary(hidden, target, coeffs)
        entries.append(
            {
                "name": f"multi_head_{num_heads}",
                "num_heads": num_heads,
                **summary,
                "cosine_gain_vs_no_op": float(summary["output_cosine_mean"] - no_op_baseline["output_cosine_mean"]),
                "head_diversity_mean": float(metrics["head_diversity"].mean().item()),
            }
        )
    return entries


__all__ = ["render_ablation_markdown", "run_torch_ablation_suite"]
