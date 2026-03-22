from __future__ import annotations

import json
from math import sqrt
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor

from .config import GRABConfig
from .eval_metrics import summarize_classification_probabilities, summarize_hidden_classification
from .householder import l2_normalize
from .retrieval import coefficient_entropy, dot_product_scores, masked_softmax, retrieve_direction, top_k_mass
from .runner import load_grab_config_file, load_torch_experiment_inputs, run_torch_experiment

try:
    import yaml
except ImportError:  # pragma: no cover - exercised when YAML support is unavailable.
    yaml = None


_DOWNSTREAM_MODULES = {"hs", "cs", "hybrid"}
_DOWNSTREAM_GOALS = {"maximize", "minimize"}
_DOWNSTREAM_VARIANT_NAMES = {"hs": "hs_grab", "cs": "cs_grab", "hybrid": "hybrid_grab"}
_DEFAULT_BASELINES = {"hs": "softmax_retrieval", "cs": "softmax_baseline", "hybrid": "softmax_retrieval"}


def load_torch_downstream_manifest(path: str | Path) -> dict[str, Any]:
    """Load and normalize a downstream evaluation manifest from JSON or YAML."""

    path = Path(path).resolve()
    payload = _load_mapping_file(path)
    unknown_keys = sorted(set(payload) - {"module", "config_path", "cases", "primary_metric", "baseline_variant", "goal", "metadata"})
    if unknown_keys:
        raise ValueError(
            "Downstream manifests may only contain keys from "
            "['baseline_variant', 'cases', 'config_path', 'goal', 'metadata', 'module', 'primary_metric']; "
            f"received unexpected keys {unknown_keys}."
        )

    module_name = str(payload.get("module", "")).lower()
    if module_name not in _DOWNSTREAM_MODULES:
        raise ValueError(f"manifest module must be one of {sorted(_DOWNSTREAM_MODULES)}.")

    if "config_path" not in payload:
        raise ValueError("manifest must define config_path.")
    config_path = _resolve_relative_path(path.parent, payload["config_path"])

    cases_payload = payload.get("cases")
    if not isinstance(cases_payload, list) or not cases_payload:
        raise ValueError("manifest must define a non-empty cases list.")

    normalized_cases: list[dict[str, Any]] = []
    for index, entry in enumerate(cases_payload):
        if not isinstance(entry, Mapping):
            raise ValueError(f"manifest case {index} must be a mapping.")
        unknown_case_keys = sorted(set(entry) - {"name", "inputs_path", "metadata"})
        if unknown_case_keys:
            raise ValueError(
                "manifest cases may only contain keys from ['inputs_path', 'metadata', 'name']; "
                f"case {index} received unexpected keys {unknown_case_keys}."
            )
        if "inputs_path" not in entry:
            raise ValueError(f"manifest case {index} must define inputs_path.")
        inputs_path = _resolve_relative_path(path.parent, entry["inputs_path"])
        case_name = str(entry.get("name") or inputs_path.stem)
        normalized_cases.append(
            {
                "name": case_name,
                "inputs_path": str(inputs_path),
                "metadata": dict(entry.get("metadata") or {}),
            }
        )

    manifest: dict[str, Any] = {
        "manifest_path": str(path),
        "module": module_name,
        "config_path": str(config_path),
        "cases": normalized_cases,
        "metadata": dict(payload.get("metadata") or {}),
    }
    if "primary_metric" in payload:
        manifest["primary_metric"] = str(payload["primary_metric"])
    if "baseline_variant" in payload:
        manifest["baseline_variant"] = str(payload["baseline_variant"])
    if "goal" in payload:
        goal = str(payload["goal"]).lower()
        if goal not in _DOWNSTREAM_GOALS:
            raise ValueError(f"manifest goal must be one of {sorted(_DOWNSTREAM_GOALS)}.")
        manifest["goal"] = goal
    return manifest


def run_torch_downstream_hypothesis(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Run a real-data downstream hypothesis study from a normalized manifest."""

    module_name = str(manifest["module"]).lower()
    if module_name not in _DOWNSTREAM_MODULES:
        raise ValueError(f"manifest module must be one of {sorted(_DOWNSTREAM_MODULES)}.")

    config = load_grab_config_file(manifest["config_path"])

    case_reports = []
    for case in manifest["cases"]:
        inputs = load_torch_experiment_inputs(case["inputs_path"])
        case_reports.append(
            evaluate_torch_downstream_case(
                module_name,
                config,
                inputs,
                case_name=case["name"],
                input_path=str(case["inputs_path"]),
                extra_metadata=dict(case.get("metadata") or {}),
            )
        )

    return finalize_torch_downstream_hypothesis_report(
        module_name,
        config,
        case_reports,
        source_metadata={
            "backend": "torch",
            "study": "downstream_hypothesis",
            "module": module_name,
            "manifest_path": str(manifest.get("manifest_path", "")),
            "num_cases": len(case_reports),
            "manifest_metadata": dict(manifest.get("metadata") or {}),
        },
        primary_metric=manifest.get("primary_metric"),
        baseline_variant=manifest.get("baseline_variant"),
        goal=manifest.get("goal"),
    )


def evaluate_torch_downstream_case(
    module_name: str,
    config: GRABConfig,
    inputs: Mapping[str, Tensor],
    *,
    case_name: str,
    input_path: str = "",
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one downstream case and the relevant baselines."""

    module_report = run_torch_experiment(
        module_name,
        config,
        inputs,
        input_metadata={
            "source": "file",
            "path": input_path,
            "case_name": case_name,
            **dict(extra_metadata or {}),
        },
    )
    baseline_summaries = _run_baselines_for_case(module_name, config, inputs)
    return {
        "name": case_name,
        "inputs_path": input_path,
        "module_summary": module_report["summary"],
        "baselines": baseline_summaries,
    }


def finalize_torch_downstream_hypothesis_report(
    module_name: str,
    config: GRABConfig,
    case_reports: list[dict[str, Any]],
    *,
    source_metadata: Mapping[str, Any],
    primary_metric: str | None = None,
    baseline_variant: str | None = None,
    goal: str | None = None,
) -> dict[str, Any]:
    """Finalize a downstream hypothesis report from evaluated cases."""

    if module_name not in _DOWNSTREAM_MODULES:
        raise ValueError(f"module_name must be one of {sorted(_DOWNSTREAM_MODULES)}.")
    if not case_reports:
        raise ValueError("case_reports must contain at least one evaluated case.")

    module_variant = _DOWNSTREAM_VARIANT_NAMES[module_name]
    resolved_primary_metric = str(primary_metric or _default_primary_metric(module_name, case_reports[0]["module_summary"]))
    resolved_baseline_variant = str(baseline_variant or _DEFAULT_BASELINES[module_name])
    resolved_goal = str(goal or _default_goal(resolved_primary_metric)).lower()
    if resolved_goal not in _DOWNSTREAM_GOALS:
        raise ValueError(f"goal must be one of {sorted(_DOWNSTREAM_GOALS)}.")

    _validate_metric_choice(
        case_reports,
        primary_metric=resolved_primary_metric,
        baseline_variant=resolved_baseline_variant,
    )

    for case in case_reports:
        module_value = float(case["module_summary"][resolved_primary_metric])
        baseline_value = float(case["baselines"][resolved_baseline_variant][resolved_primary_metric])
        improvement = _metric_improvement(module_value, baseline_value, goal=resolved_goal)
        case["primary_metric_value"] = module_value
        case["baseline_metric_value"] = baseline_value
        case["improvement_vs_baseline"] = improvement
        case["passed_case"] = improvement > 0.0

    improvement_summary = _summarize_numeric(case["improvement_vs_baseline"] for case in case_reports)
    variant_aggregates = _aggregate_variant_summaries(case_reports, module_variant=module_variant)

    report = {
        "metadata": dict(source_metadata),
        "config": config.to_dict(),
        "hypothesis": {
            "description": (
                f"{module_variant} improves {resolved_primary_metric} relative to {resolved_baseline_variant} on the provided downstream cases."
            ),
            "module_variant": module_variant,
            "baseline_variant": resolved_baseline_variant,
            "primary_metric": resolved_primary_metric,
            "goal": resolved_goal,
            "passed": improvement_summary["min"] > 0.0,
            "improvement_summary": improvement_summary,
        },
        "cases": case_reports,
        "aggregates": variant_aggregates,
        "summary": {
            "num_cases": len(case_reports),
            "num_passing_cases": int(sum(bool(case["passed_case"]) for case in case_reports)),
            "all_cases_passed": all(bool(case["passed_case"]) for case in case_reports),
        },
    }
    return report


def run_torch_downstream_hypothesis_file(path: str | Path) -> dict[str, Any]:
    """Load a downstream manifest from disk and run the study."""

    manifest = load_torch_downstream_manifest(path)
    return run_torch_downstream_hypothesis(manifest)


def render_downstream_hypothesis_markdown(report: Mapping[str, Any]) -> str:
    """Render a compact Markdown report for a downstream hypothesis study."""

    hypothesis = report["hypothesis"]
    lines = [
        "# GRAB Downstream Hypothesis Report",
        "",
        f"Module: `{report['metadata']['module']}`",
        f"Cases: `{report['summary']['num_cases']}`",
        "",
        "## Hypothesis",
        "",
        f"- Description: `{hypothesis['description']}`",
        f"- Status: `{'PASS' if hypothesis['passed'] else 'FAIL'}`",
        f"- Improvement summary: `mean {hypothesis['improvement_summary']['mean']:.4f}, min {hypothesis['improvement_summary']['min']:.4f}, max {hypothesis['improvement_summary']['max']:.4f}`",
        "",
        "## Case Results",
        "",
        "| Case | Module value | Baseline value | Improvement | Status |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for case in report["cases"]:
        lines.append(
            "| {name} | {module_value:.4f} | {baseline_value:.4f} | {improvement:.4f} | {status} |".format(
                name=case["name"],
                module_value=case["primary_metric_value"],
                baseline_value=case["baseline_metric_value"],
                improvement=case["improvement_vs_baseline"],
                status="PASS" if case["passed_case"] else "FAIL",
            )
        )

    lines.extend(
        [
            "",
            "## Variant Aggregates",
            "",
            "| Variant | Primary metric | Class accuracy | Class NLL | Class ECE | Target mass | Entropy |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    primary_metric = hypothesis["primary_metric"]
    for variant_name, metrics in report["aggregates"].items():
        lines.append(
            "| {name} | {primary} | {class_accuracy} | {class_nll} | {class_ece} | {target_mass} | {entropy} |".format(
                name=variant_name,
                primary=_format_summary(metrics.get(primary_metric)),
                class_accuracy=_format_summary(metrics.get("class_accuracy_mean")),
                class_nll=_format_summary(metrics.get("class_nll_mean")),
                class_ece=_format_summary(metrics.get("class_ece_mean")),
                target_mass=_format_summary(metrics.get("target_mass_mean")),
                entropy=_format_summary(metrics.get("entropy_mean") or metrics.get("coeff_entropy_mean")),
            )
        )

    lines.extend(
        [
            "",
            "Each case should be an exported runner-format tensor file from the real task pipeline.",
        ]
    )
    return "\n".join(lines) + "\n"


def _load_mapping_file(path: str | Path) -> dict[str, Any]:
    """Load a mapping from a JSON or YAML file."""

    path = Path(path)
    suffix = path.suffix.lower()
    payload_text = path.read_text(encoding="utf-8")

    if suffix == ".json":
        data = json.loads(payload_text)
    elif suffix in {".yaml", ".yml"}:
        if yaml is None:
            raise ImportError(
                "YAML manifests require PyYAML. Install it directly or use the `grab[runner]` extra."
            )
        data = yaml.safe_load(payload_text)
    else:
        raise ValueError(
            f"Unsupported file extension {suffix!r}; expected .json, .yaml, or .yml."
        )

    if not isinstance(data, Mapping):
        raise ValueError(f"Expected a mapping at the top level of {path}.")
    return dict(data)


def _resolve_relative_path(base_dir: Path, value: Any) -> Path:
    """Resolve a relative manifest path against the manifest directory."""

    path = Path(str(value))
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def _run_baselines_for_case(
    module_name: str,
    config: GRABConfig,
    inputs: Mapping[str, Tensor],
) -> dict[str, dict[str, float]]:
    """Run the supported baselines for one downstream case."""

    if module_name == "hs":
        return {
            "no_op": _summarize_retrieval_hidden(
                hidden=_canonicalize_hidden(inputs["x"], name="x", hidden_dim=config.hidden_dim),
                inputs=inputs,
                coeffs=None,
                entropy=None,
                top_k_mass_values=None,
                beta=config.beta,
                eps=config.eps,
            ),
            "softmax_retrieval": _run_hidden_retrieval_baseline(inputs, config),
        }
    if module_name == "cs":
        return {"softmax_baseline": _run_softmax_routing_baseline(inputs, config)}
    return {
        "no_op": _summarize_retrieval_hidden(
            hidden=_canonicalize_hidden(inputs["x"], name="x", hidden_dim=config.hidden_dim),
            inputs=inputs,
            coeffs=None,
            entropy=None,
            top_k_mass_values=None,
            beta=config.beta,
            eps=config.eps,
        ),
        "softmax_retrieval": _run_router_retrieval_baseline(inputs, config),
    }


def _run_hidden_retrieval_baseline(inputs: Mapping[str, Tensor], config: GRABConfig) -> dict[str, float]:
    """Run a plain softmax retrieval baseline using hidden-state scoring."""

    hidden = _canonicalize_hidden(inputs["x"], name="x", hidden_dim=config.hidden_dim)
    memory = _canonicalize_memory(inputs["memory"], batch_size=hidden.shape[0], hidden_dim=config.hidden_dim)
    scores = dot_product_scores(hidden, memory, beta=config.beta)
    retrieval = retrieve_direction(
        scores=scores,
        memory=memory,
        token_mask=_canonicalize_token_mask(inputs.get("mask"), batch_size=hidden.shape[0], seq_len=hidden.shape[1]),
        memory_mask=inputs.get("memory_mask"),
        top_k=None,
        metrics_top_k=config.metrics_top_k,
        eps=config.eps,
        fallback=hidden,
    )
    return _summarize_retrieval_hidden(
        hidden=retrieval.retrieved,
        inputs=inputs,
        coeffs=retrieval.coeffs,
        entropy=retrieval.entropy,
        top_k_mass_values=retrieval.top_k_mass,
        beta=config.beta,
        eps=config.eps,
    )


def _run_router_retrieval_baseline(inputs: Mapping[str, Tensor], config: GRABConfig) -> dict[str, float]:
    """Run a plain softmax-memory retrieval baseline from router logits."""

    hidden = _canonicalize_hidden(inputs["x"], name="x", hidden_dim=config.hidden_dim)
    memory = _canonicalize_memory(inputs["memory"], batch_size=hidden.shape[0], hidden_dim=config.hidden_dim)
    base_logits = _canonicalize_logits(inputs["base_logits"], num_memories=config.num_memories)
    retrieval = retrieve_direction(
        scores=base_logits,
        memory=memory,
        token_mask=_canonicalize_token_mask(inputs.get("mask"), batch_size=hidden.shape[0], seq_len=hidden.shape[1]),
        memory_mask=inputs.get("memory_mask"),
        top_k=None,
        metrics_top_k=config.metrics_top_k,
        eps=config.eps,
        fallback=hidden,
    )
    return _summarize_retrieval_hidden(
        hidden=retrieval.retrieved,
        inputs=inputs,
        coeffs=retrieval.coeffs,
        entropy=retrieval.entropy,
        top_k_mass_values=retrieval.top_k_mass,
        beta=config.beta,
        eps=config.eps,
    )


def _run_softmax_routing_baseline(inputs: Mapping[str, Tensor], config: GRABConfig) -> dict[str, float]:
    """Run a plain softmax routing baseline from raw base logits."""

    coeffs = _canonicalize_logits(inputs["base_logits"], num_memories=config.num_memories)
    mask = _canonicalize_token_mask(inputs.get("mask"), batch_size=coeffs.shape[0], seq_len=coeffs.shape[1])
    coeffs = masked_softmax(coeffs, mask=None, dim=-1, eps=config.eps)
    if mask is not None:
        coeffs = coeffs * mask.unsqueeze(-1).to(dtype=coeffs.dtype)

    summary = {
        "entropy_mean": _masked_mean(coefficient_entropy(coeffs, eps=config.eps), mask),
        "top_k_mass_mean": _masked_mean(top_k_mass(coeffs, k=config.metrics_top_k), mask),
    }
    labels = _canonicalize_labels(
        inputs.get("labels"),
        batch_size=coeffs.shape[0],
        seq_len=coeffs.shape[1],
    )
    if labels is not None:
        target_mass = coeffs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
        target_accuracy = coeffs.argmax(dim=-1) == labels
        summary["target_mass_mean"] = _masked_mean(target_mass, mask)
        summary["target_accuracy_mean"] = _masked_mean(target_accuracy.to(dtype=coeffs.dtype), mask)
        summary.update(
            summarize_classification_probabilities(
                coeffs,
                labels,
                mask=mask,
                eps=config.eps,
            )
        )
    return summary


def _summarize_retrieval_hidden(
    *,
    hidden: Tensor,
    inputs: Mapping[str, Tensor],
    coeffs: Tensor | None,
    entropy: Tensor | None,
    top_k_mass_values: Tensor | None,
    beta: float,
    eps: float,
) -> dict[str, float]:
    """Summarize a retrieval-style hidden output against optional task targets."""

    mask = _canonicalize_token_mask(inputs.get("mask"), batch_size=hidden.shape[0], seq_len=hidden.shape[1])
    summary = {
        "output_norm_mean": _masked_mean(torch.linalg.vector_norm(hidden, dim=-1), mask),
    }
    target = _canonicalize_target(inputs.get("target"), batch_size=hidden.shape[0], seq_len=hidden.shape[1], hidden_dim=hidden.shape[-1])
    if target is not None:
        output_cosine = (l2_normalize(hidden, eps=eps) * l2_normalize(target, eps=eps)).sum(dim=-1)
        summary["output_target_cosine_mean"] = _masked_mean(output_cosine, mask)
    labels = _canonicalize_labels(inputs.get("labels"), batch_size=hidden.shape[0], seq_len=hidden.shape[1])
    if coeffs is not None and labels is not None:
        target_mass = coeffs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
        target_accuracy = coeffs.argmax(dim=-1) == labels
        summary["target_mass_mean"] = _masked_mean(target_mass, mask)
        summary["target_accuracy_mean"] = _masked_mean(target_accuracy.to(dtype=coeffs.dtype), mask)
    if labels is not None and "memory" in inputs:
        summary.update(
            summarize_hidden_classification(
                hidden,
                inputs["memory"],
                labels,
                beta=beta,
                mask=mask,
                memory_mask=inputs.get("memory_mask"),
                eps=eps,
            )
        )
    if entropy is not None:
        summary["coeff_entropy_mean"] = _masked_mean(entropy, mask)
    if top_k_mass_values is not None:
        summary["top_k_mass_mean"] = _masked_mean(top_k_mass_values, mask)
    return summary


def _canonicalize_hidden(hidden: Tensor, *, name: str, hidden_dim: int) -> Tensor:
    """Canonicalize a hidden tensor to shape [B, L, D]."""

    hidden = torch.as_tensor(hidden, dtype=torch.float32)
    if hidden.ndim == 2:
        hidden = hidden.unsqueeze(1)
    elif hidden.ndim != 3:
        raise ValueError(f"{name} must have shape [B, D] or [B, L, D]; received {tuple(hidden.shape)}.")
    if hidden.shape[-1] != hidden_dim:
        raise ValueError(f"{name} final dim must match hidden_dim={hidden_dim}; received shape {tuple(hidden.shape)}.")
    return l2_normalize(hidden, eps=1e-8)


def _canonicalize_memory(memory: Tensor, *, batch_size: int, hidden_dim: int) -> Tensor:
    """Canonicalize a memory bank to shape [B, K, D]."""

    memory = torch.as_tensor(memory, dtype=torch.float32)
    if memory.ndim == 2:
        if memory.shape[-1] != hidden_dim:
            raise ValueError(f"memory final dim must match hidden_dim={hidden_dim}; received shape {tuple(memory.shape)}.")
        memory = memory.unsqueeze(0).expand(batch_size, -1, -1)
    elif memory.ndim == 3:
        if memory.shape[0] != batch_size or memory.shape[-1] != hidden_dim:
            raise ValueError(
                f"memory with shape {tuple(memory.shape)} must agree with batch_size={batch_size} and hidden_dim={hidden_dim}."
            )
    else:
        raise ValueError(f"memory must have shape [K, D] or [B, K, D]; received {tuple(memory.shape)}.")
    return l2_normalize(memory, eps=1e-8)


def _canonicalize_logits(logits: Tensor, *, num_memories: int) -> Tensor:
    """Canonicalize routing logits to shape [B, L, K]."""

    logits = torch.as_tensor(logits, dtype=torch.float32)
    if logits.ndim == 2:
        logits = logits.unsqueeze(1)
    elif logits.ndim != 3:
        raise ValueError(f"logits must have shape [B, K] or [B, L, K]; received {tuple(logits.shape)}.")
    if logits.shape[-1] != num_memories:
        raise ValueError(f"logits final dim must match num_memories={num_memories}; received shape {tuple(logits.shape)}.")
    return logits


def _canonicalize_token_mask(mask: Tensor | None, *, batch_size: int, seq_len: int) -> Tensor | None:
    """Canonicalize an optional token mask to shape [B, L]."""

    if mask is None:
        return None
    mask = torch.as_tensor(mask, dtype=torch.bool)
    if mask.ndim == 1:
        mask = mask.unsqueeze(1)
    elif mask.ndim != 2:
        raise ValueError(f"mask must have shape [B] or [B, L]; received {tuple(mask.shape)}.")
    if mask.shape[0] != batch_size or mask.shape[1] != seq_len:
        raise ValueError(f"mask with shape {tuple(mask.shape)} must match [B, L] = [{batch_size}, {seq_len}].")
    return mask


def _canonicalize_labels(labels: Tensor | None, *, batch_size: int, seq_len: int) -> Tensor | None:
    """Canonicalize optional labels to shape [B, L]."""

    if labels is None:
        return None
    labels = torch.as_tensor(labels, dtype=torch.long)
    if labels.ndim == 1:
        labels = labels.unsqueeze(1)
    elif labels.ndim != 2:
        raise ValueError(f"labels must have shape [B] or [B, L]; received {tuple(labels.shape)}.")
    if labels.shape[0] != batch_size or labels.shape[1] != seq_len:
        raise ValueError(f"labels with shape {tuple(labels.shape)} must match [B, L] = [{batch_size}, {seq_len}].")
    return labels


def _canonicalize_target(
    target: Tensor | None,
    *,
    batch_size: int,
    seq_len: int,
    hidden_dim: int,
) -> Tensor | None:
    """Canonicalize an optional target tensor to shape [B, L, D]."""

    if target is None:
        return None
    target = torch.as_tensor(target, dtype=torch.float32)
    if target.ndim == 2:
        target = target.unsqueeze(1)
    elif target.ndim != 3:
        raise ValueError(f"target must have shape [B, D] or [B, L, D]; received {tuple(target.shape)}.")
    if target.shape[0] != batch_size or target.shape[1] != seq_len or target.shape[-1] != hidden_dim:
        raise ValueError(
            f"target with shape {tuple(target.shape)} must match [B, L, D] = [{batch_size}, {seq_len}, {hidden_dim}]."
        )
    return target


def _default_primary_metric(module_name: str, module_summary: Mapping[str, Any]) -> str:
    """Infer a reasonable primary metric when the manifest omits one."""

    if module_name in {"hs", "hybrid"}:
        for metric_name in (
            "class_nll_mean",
            "class_ece_mean",
            "class_accuracy_mean",
            "output_target_cosine_mean",
            "target_accuracy_mean",
            "target_mass_mean",
        ):
            if metric_name in module_summary:
                return metric_name
    else:
        for metric_name in (
            "class_nll_mean",
            "class_ece_mean",
            "class_accuracy_mean",
            "target_accuracy_mean",
            "target_mass_mean",
            "top_k_mass_mean",
            "entropy_mean",
        ):
            if metric_name in module_summary:
                return metric_name
    raise ValueError(
        "Could not infer primary_metric from the available module summary keys. "
        "Set primary_metric explicitly in the downstream manifest."
    )


def _default_goal(primary_metric: str) -> str:
    """Infer whether the primary metric should be maximized or minimized."""

    normalized = primary_metric.lower()
    if any(keyword in normalized for keyword in ("entropy", "nll", "brier", "ece", "risk", "loss")):
        return "minimize"
    return "maximize"


def _validate_metric_choice(
    case_reports: list[dict[str, Any]],
    *,
    primary_metric: str,
    baseline_variant: str,
) -> None:
    """Ensure every case exposes the chosen primary metric and baseline."""

    for case in case_reports:
        if baseline_variant not in case["baselines"]:
            raise ValueError(
                f"baseline_variant {baseline_variant!r} is unavailable for case {case['name']}; "
                f"available baselines are {sorted(case['baselines'])}."
            )
        if primary_metric not in case["module_summary"]:
            raise ValueError(
                f"primary_metric {primary_metric!r} is unavailable in the module summary for case {case['name']}."
            )
        if primary_metric not in case["baselines"][baseline_variant]:
            raise ValueError(
                f"primary_metric {primary_metric!r} is unavailable for baseline {baseline_variant!r} in case {case['name']}."
            )


def _metric_improvement(module_value: float, baseline_value: float, *, goal: str) -> float:
    """Convert a module-versus-baseline comparison into a positive-is-better improvement."""

    if goal == "maximize":
        return module_value - baseline_value
    return baseline_value - module_value


def _aggregate_variant_summaries(
    case_reports: list[dict[str, Any]],
    *,
    module_variant: str,
) -> dict[str, dict[str, dict[str, int | float]]]:
    """Aggregate variant summaries across cases."""

    buckets: dict[str, dict[str, list[float]]] = {}
    for case in case_reports:
        variants = {module_variant: case["module_summary"], **case["baselines"]}
        for variant_name, metrics in variants.items():
            variant_bucket = buckets.setdefault(variant_name, {})
            for metric_name, value in metrics.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                variant_bucket.setdefault(metric_name, []).append(float(value))

    return {
        variant_name: {
            metric_name: _summarize_numeric(values)
            for metric_name, values in metric_buckets.items()
        }
        for variant_name, metric_buckets in buckets.items()
    }


def _summarize_numeric(values) -> dict[str, int | float]:
    """Summarize numeric values with simple deterministic statistics."""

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


def _masked_mean(values: Tensor, mask: Tensor | None) -> float:
    """Compute a mean over valid positions."""

    if mask is None:
        return float(values.float().mean().item())
    valid_values = values[mask]
    if valid_values.numel() == 0:
        return 0.0
    return float(valid_values.float().mean().item())


def _format_summary(summary: Mapping[str, int | float] | None) -> str:
    """Format a mean and standard deviation pair for Markdown tables."""

    if summary is None:
        return "-"
    return f"{summary['mean']:.4f} +/- {summary['std']:.4f}"


__all__ = [
    "evaluate_torch_downstream_case",
    "finalize_torch_downstream_hypothesis_report",
    "load_torch_downstream_manifest",
    "render_downstream_hypothesis_markdown",
    "run_torch_downstream_hypothesis",
    "run_torch_downstream_hypothesis_file",
]
