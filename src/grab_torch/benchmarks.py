from __future__ import annotations

import time
from typing import Any, Callable, Mapping

import torch
from torch import Tensor

from .config import GRABConfig
from .cs_grab import CSGRAB
from .hs_grab import HSGRAB
from .hybrid import HybridGRAB
from .retrieval import coefficient_entropy, dot_product_scores, retrieve_direction


def _normalize(x: Tensor, eps: float = 1e-8) -> Tensor:
    """Normalize vectors along the final axis."""

    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def _tensor_bytes(value: Any) -> int:
    """Approximate the tensor footprint of nested torch outputs."""

    if isinstance(value, Tensor):
        return int(value.numel() * value.element_size())
    if isinstance(value, Mapping):
        return sum(_tensor_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_tensor_bytes(item) for item in value)
    return 0


def _parameter_bytes(module: torch.nn.Module | None) -> int:
    """Approximate the parameter footprint for a torch module."""

    if module is None:
        return 0
    return sum(int(parameter.numel() * parameter.element_size()) for parameter in module.parameters())


def _measure_runtime(fn: Callable[[], Any], *, warmup: int, repeats: int) -> tuple[Any, float]:
    """Measure average forward runtime in milliseconds on a fixed callable."""

    with torch.inference_mode():
        for _ in range(warmup):
            fn()

        start = time.perf_counter()
        result = None
        for _ in range(repeats):
            result = fn()
        elapsed_ms = (time.perf_counter() - start) * 1000.0 / repeats
    return result, float(elapsed_ms)


def _validate_benchmark_inputs(
    *,
    retrieval_batch_size: int,
    routing_batch_size: int,
    routing_seq_len: int,
    hidden_dim: int,
    num_memories: int,
    warmup: int,
    repeats: int,
) -> None:
    """Validate benchmark settings before constructing synthetic cases."""

    if retrieval_batch_size <= 0:
        raise ValueError("retrieval_batch_size must be positive.")
    if routing_batch_size <= 0:
        raise ValueError("routing_batch_size must be positive.")
    if routing_seq_len <= 1:
        raise ValueError("routing_seq_len must be at least 2 so masked and unmasked tokens are both exercised.")
    if hidden_dim <= 0:
        raise ValueError("hidden_dim must be positive.")
    if num_memories <= 1:
        raise ValueError("num_memories must be at least 2 for distractor benchmarks.")
    if warmup < 0:
        raise ValueError("warmup must be non-negative.")
    if repeats <= 0:
        raise ValueError("repeats must be positive.")


def _build_retrieval_case(
    *,
    batch_size: int,
    hidden_dim: int,
    num_memories: int,
    seed: int,
) -> dict[str, Tensor]:
    """Create a synthetic retrieval-with-distractors benchmark case."""

    generator = torch.Generator().manual_seed(seed)
    target = torch.zeros(hidden_dim, dtype=torch.float32)
    target[0] = 1.0

    distractors = torch.randn(num_memories - 1, hidden_dim, generator=generator)
    distractors[:, 0] = 0.1 * distractors[:, 0]
    distractors = distractors - (distractors @ target).unsqueeze(-1) * target.unsqueeze(0)
    distractors = _normalize(distractors)
    memory = torch.cat([target.unsqueeze(0), distractors], dim=0)

    x = memory[torch.zeros(batch_size, dtype=torch.long)] + (0.45 * torch.randn(batch_size, hidden_dim, generator=generator))
    x[:, 0] += 0.25
    x = _normalize(x)
    labels = torch.zeros(batch_size, dtype=torch.long)

    base_logits = torch.full((batch_size, num_memories), -0.05, dtype=torch.float32)
    base_logits[:, 0] = 0.05
    base_logits = base_logits + (0.01 * torch.randn(batch_size, num_memories, generator=generator))
    mark_signal = torch.full((batch_size, num_memories), -0.2, dtype=torch.float32)
    mark_signal[:, 0] = 1.0

    return {
        "x": x,
        "memory": memory,
        "labels": labels,
        "base_logits": base_logits,
        "mark_signal": mark_signal,
    }


def _build_routing_case(
    *,
    batch_size: int,
    seq_len: int,
    num_memories: int,
    seed: int,
) -> dict[str, Tensor]:
    """Create a synthetic routing benchmark case."""

    generator = torch.Generator().manual_seed(seed)
    target_indices = torch.arange(batch_size * seq_len, dtype=torch.long).reshape(batch_size, seq_len) % num_memories

    base_logits = 0.03 * torch.randn(batch_size, seq_len, num_memories, generator=generator)
    base_logits[..., 0] += 0.18

    mark_signal = torch.full((batch_size, seq_len, num_memories), -0.12, dtype=torch.float32)
    mark_signal.scatter_(dim=-1, index=target_indices.unsqueeze(-1), value=0.48)

    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    mask[:, -1] = False

    return {
        "base_logits": base_logits,
        "mark_signal": mark_signal,
        "mask": mask,
        "labels": target_indices,
    }


def _retrieval_summary(output: Tensor, target: Tensor, coeffs: Tensor | None) -> dict[str, float | None]:
    """Summarize cosine and routing quality for a retrieval variant."""

    output_cosine = (output * target).sum(dim=-1)
    summary: dict[str, float | None] = {
        "output_cosine_mean": float(output_cosine.mean().item()),
        "target_mass_mean": None,
        "target_accuracy_mean": None,
    }
    if coeffs is not None:
        target_mass = coeffs[:, 0]
        summary["target_mass_mean"] = float(target_mass.mean().item())
        summary["target_accuracy_mean"] = float((coeffs.argmax(dim=-1) == 0).to(dtype=coeffs.dtype).mean().item())
    return summary


def _routing_summary(coeffs: Tensor, labels: Tensor, mask: Tensor) -> dict[str, float]:
    """Summarize entropy and routing quality for a routing variant."""

    valid_coeffs = coeffs[mask]
    valid_labels = labels[mask]
    target_mass = valid_coeffs.gather(dim=-1, index=valid_labels.unsqueeze(-1)).squeeze(-1)
    return {
        "entropy_mean": float(coefficient_entropy(valid_coeffs).mean().item()),
        "top1_mass_mean": float(valid_coeffs.max(dim=-1).values.mean().item()),
        "target_mass_mean": float(target_mass.mean().item()),
        "target_accuracy_mean": float((valid_coeffs.argmax(dim=-1) == valid_labels).to(dtype=valid_coeffs.dtype).mean().item()),
    }


def run_torch_benchmark_suite(
    *,
    seed: int = 404,
    retrieval_batch_size: int = 128,
    routing_batch_size: int = 16,
    routing_seq_len: int = 12,
    hidden_dim: int = 8,
    num_memories: int = 17,
    warmup: int = 5,
    repeats: int = 25,
) -> dict[str, Any]:
    """Run a compact torch benchmark suite for retrieval and routing variants."""

    _validate_benchmark_inputs(
        retrieval_batch_size=retrieval_batch_size,
        routing_batch_size=routing_batch_size,
        routing_seq_len=routing_seq_len,
        hidden_dim=hidden_dim,
        num_memories=num_memories,
        warmup=warmup,
        repeats=repeats,
    )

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

    hs_model = HSGRAB(
        GRABConfig(
            hidden_dim=hidden_dim,
            num_memories=num_memories,
            num_steps=2,
            beta=8.0,
            gate_init=0.75,
            anchor_mode="sequence_mean",
        )
    )
    hybrid_model = HybridGRAB(
        GRABConfig(
            hidden_dim=hidden_dim,
            num_memories=num_memories,
            num_steps=2,
            eta=1.0,
            lambda_base=1.0,
            tau=0.25,
            temperature=0.35,
            gate_init=0.5,
            anchor_mode="sequence_mean",
        )
    )
    cs_model = CSGRAB(
        GRABConfig(
            hidden_dim=max(hidden_dim, num_memories),
            num_memories=num_memories,
            num_steps=3,
            eta=1.0,
            lambda_base=1.0,
            tau=1.5,
            temperature=0.75,
            use_entropy_reg=True,
            entropy_reg_weight=0.5,
            use_load_balance_reg=True,
            load_balance_reg_weight=1.0,
            metrics_top_k=1,
        )
    )
    hs_model.eval()
    hybrid_model.eval()
    cs_model.eval()

    with torch.inference_mode():
        target = retrieval_case["memory"][retrieval_case["labels"]]

        def no_op_variant() -> dict[str, Any]:
            output = _normalize(retrieval_case["x"])
            return {"output": output}

        def softmax_variant() -> dict[str, Any]:
            hidden = _normalize(retrieval_case["x"]).unsqueeze(1)
            memory_bank = retrieval_case["memory"].unsqueeze(0).expand(retrieval_case["x"].shape[0], -1, -1)
            scores = dot_product_scores(hidden, memory_bank, beta=8.0)
            retrieval = retrieve_direction(
                scores=scores,
                memory=memory_bank,
                token_mask=None,
                memory_mask=None,
                top_k=None,
                metrics_top_k=1,
                eps=1e-8,
                fallback=hidden,
            )
            return {"output": retrieval.retrieved.squeeze(1), "coeffs": retrieval.coeffs.squeeze(1)}

        def hs_variant() -> dict[str, Any]:
            output, metrics = hs_model(retrieval_case["x"], retrieval_case["memory"])
            coeffs = metrics["coeffs"].squeeze(1) if metrics["coeffs"].ndim == 3 else metrics["coeffs"]
            return {"output": output, "coeffs": coeffs, "metrics": metrics}

        def hybrid_variant() -> dict[str, Any]:
            output, coeffs, logits, metrics = hybrid_model(
                retrieval_case["x"],
                retrieval_case["memory"],
                retrieval_case["base_logits"],
                retrieval_case["mark_signal"],
            )
            return {"output": output, "coeffs": coeffs, "logits": logits, "metrics": metrics}

        no_op_result, no_op_runtime_ms = _measure_runtime(no_op_variant, warmup=warmup, repeats=repeats)
        softmax_result, softmax_runtime_ms = _measure_runtime(softmax_variant, warmup=warmup, repeats=repeats)
        hs_result, hs_runtime_ms = _measure_runtime(hs_variant, warmup=warmup, repeats=repeats)
        hybrid_result, hybrid_runtime_ms = _measure_runtime(hybrid_variant, warmup=warmup, repeats=repeats)

        retrieval_variants = {
            "no_op": {
                **_retrieval_summary(no_op_result["output"], target, None),
                "runtime_ms": no_op_runtime_ms,
                "parameter_bytes": 0,
                "output_bytes": _tensor_bytes(no_op_result),
            },
            "softmax_retrieval": {
                **_retrieval_summary(softmax_result["output"], target, softmax_result["coeffs"]),
                "runtime_ms": softmax_runtime_ms,
                "parameter_bytes": 0,
                "output_bytes": _tensor_bytes(softmax_result),
            },
            "hs_grab": {
                **_retrieval_summary(hs_result["output"], target, hs_result["coeffs"]),
                "runtime_ms": hs_runtime_ms,
                "parameter_bytes": _parameter_bytes(hs_model),
                "output_bytes": _tensor_bytes(hs_result),
            },
            "hybrid_grab": {
                **_retrieval_summary(hybrid_result["output"], target, hybrid_result["coeffs"]),
                "runtime_ms": hybrid_runtime_ms,
                "parameter_bytes": _parameter_bytes(hybrid_model),
                "output_bytes": _tensor_bytes(hybrid_result),
            },
        }

        no_op_cosine = retrieval_variants["no_op"]["output_cosine_mean"]
        for variant in retrieval_variants.values():
            variant["cosine_gain_vs_no_op"] = float(variant["output_cosine_mean"] - no_op_cosine)
            variant["reported_bytes"] = int(variant["parameter_bytes"] + variant["output_bytes"])

        def routing_softmax_variant() -> dict[str, Any]:
            coeffs = torch.softmax(routing_case["base_logits"], dim=-1)
            return {"coeffs": coeffs}

        def routing_cs_variant() -> dict[str, Any]:
            coeffs, logits, metrics = cs_model(
                routing_case["base_logits"],
                routing_case["mark_signal"],
                mask=routing_case["mask"],
            )
            return {"coeffs": coeffs, "logits": logits, "metrics": metrics}

        routing_softmax_result, routing_softmax_runtime_ms = _measure_runtime(
            routing_softmax_variant,
            warmup=warmup,
            repeats=repeats,
        )
        routing_cs_result, routing_cs_runtime_ms = _measure_runtime(
            routing_cs_variant,
            warmup=warmup,
            repeats=repeats,
        )

        routing_variants = {
            "softmax_baseline": {
                **_routing_summary(routing_softmax_result["coeffs"], routing_case["labels"], routing_case["mask"]),
                "runtime_ms": routing_softmax_runtime_ms,
                "parameter_bytes": 0,
                "output_bytes": _tensor_bytes(routing_softmax_result),
            },
            "cs_grab": {
                **_routing_summary(routing_cs_result["coeffs"], routing_case["labels"], routing_case["mask"]),
                "runtime_ms": routing_cs_runtime_ms,
                "parameter_bytes": _parameter_bytes(cs_model),
                "output_bytes": _tensor_bytes(routing_cs_result),
            },
        }

        softmax_entropy = routing_variants["softmax_baseline"]["entropy_mean"]
        softmax_top1 = routing_variants["softmax_baseline"]["top1_mass_mean"]
        for variant in routing_variants.values():
            variant["entropy_shift_vs_softmax"] = float(variant["entropy_mean"] - softmax_entropy)
            variant["top1_mass_shift_vs_softmax"] = float(variant["top1_mass_mean"] - softmax_top1)
            variant["reported_bytes"] = int(variant["parameter_bytes"] + variant["output_bytes"])

    return {
        "metadata": {
            "backend": "torch",
            "seed": seed,
            "memory_report": "reported_bytes = parameter_bytes + output_bytes",
        },
        "retrieval": {
            "variants": retrieval_variants,
            "settings": {
                "batch_size": retrieval_batch_size,
                "hidden_dim": hidden_dim,
                "num_memories": num_memories,
                "repeats": repeats,
                "warmup": warmup,
            },
        },
        "routing": {
            "variants": routing_variants,
            "settings": {
                "batch_size": routing_batch_size,
                "seq_len": routing_seq_len,
                "num_memories": num_memories,
                "repeats": repeats,
                "warmup": warmup,
            },
        },
        "summary": {
            "best_retrieval_variant": max(
                retrieval_variants.items(),
                key=lambda item: item[1]["output_cosine_mean"],
            )[0],
            "best_routing_variant": max(
                routing_variants.items(),
                key=lambda item: item[1]["top1_mass_mean"],
            )[0],
        },
    }


def render_benchmark_markdown(report: Mapping[str, Any]) -> str:
    """Render a compact Markdown summary for a benchmark report."""

    retrieval_lines = [
        "# GRAB Benchmark Report",
        "",
        "Backend: `torch`",
        "",
        "## Retrieval Benchmark",
        "",
        "| Variant | Cosine | Gain vs no-op | Target mass | Runtime ms | Reported bytes | Param bytes | Output bytes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in report["retrieval"]["variants"].items():
        target_mass = metrics["target_mass_mean"]
        retrieval_lines.append(
            "| {name} | {cosine:.4f} | {gain:.4f} | {target_mass} | {runtime:.4f} | {reported_bytes} | {params} | {output_bytes} |".format(
                name=name,
                cosine=metrics["output_cosine_mean"],
                gain=metrics["cosine_gain_vs_no_op"],
                target_mass="-" if target_mass is None else f"{target_mass:.4f}",
                runtime=metrics["runtime_ms"],
                reported_bytes=metrics["reported_bytes"],
                params=metrics["parameter_bytes"],
                output_bytes=metrics["output_bytes"],
            )
        )

    routing_lines = [
        "",
        "## Routing Benchmark",
        "",
        "| Variant | Entropy | Entropy shift | Top1 mass | Top1 shift | Target mass | Runtime ms | Reported bytes | Param bytes | Output bytes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in report["routing"]["variants"].items():
        routing_lines.append(
            "| {name} | {entropy:.4f} | {entropy_shift:.4f} | {top1:.4f} | {top1_shift:.4f} | {target_mass:.4f} | {runtime:.4f} | {reported_bytes} | {params} | {output_bytes} |".format(
                name=name,
                entropy=metrics["entropy_mean"],
                entropy_shift=metrics["entropy_shift_vs_softmax"],
                top1=metrics["top1_mass_mean"],
                top1_shift=metrics["top1_mass_shift_vs_softmax"],
                target_mass=metrics["target_mass_mean"],
                runtime=metrics["runtime_ms"],
                reported_bytes=metrics["reported_bytes"],
                params=metrics["parameter_bytes"],
                output_bytes=metrics["output_bytes"],
            )
        )

    summary_lines = [
        "",
        "## Summary",
        "",
        f"- Best retrieval variant: `{report['summary']['best_retrieval_variant']}`",
        f"- Best routing variant: `{report['summary']['best_routing_variant']}`",
        "",
        "Reported bytes are a deterministic tensor-footprint proxy, not allocator peak memory.",
    ]
    return "\n".join(retrieval_lines + routing_lines + summary_lines) + "\n"


__all__ = ["render_benchmark_markdown", "run_torch_benchmark_suite"]
