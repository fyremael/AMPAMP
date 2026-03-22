from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor

from .config import GRABConfig
from .cs_grab import CSGRAB
from .eval_metrics import summarize_classification_probabilities, summarize_hidden_classification
from .householder import l2_normalize
from .hs_grab import HSGRAB
from .hybrid import HybridGRAB
from .io import metrics_to_python

try:
    import yaml
except ImportError:  # pragma: no cover - exercised when YAML support is unavailable.
    yaml = None


_FLOAT_INPUT_KEYS = {"x", "memory", "base_logits", "mark_signal", "anchor", "target"}
_BOOL_INPUT_KEYS = {"mask", "memory_mask"}
_LONG_INPUT_KEYS = {"labels"}
_ALLOWED_INPUT_KEYS = _FLOAT_INPUT_KEYS | _BOOL_INPUT_KEYS | _LONG_INPUT_KEYS
_RUNNER_MODULES = {"hs", "cs", "hybrid"}


def load_grab_config_file(path: str | Path) -> GRABConfig:
    """Load a :class:`GRABConfig` from a JSON or YAML file."""

    payload = _load_mapping_file(path)
    return GRABConfig.from_dict(payload)


def load_torch_experiment_inputs(path: str | Path) -> dict[str, Tensor]:
    """Load torch experiment inputs from a JSON or YAML file."""

    payload = _load_mapping_file(path)
    unknown_keys = sorted(set(payload) - _ALLOWED_INPUT_KEYS)
    if unknown_keys:
        raise ValueError(
            "Experiment input files may only contain keys from "
            f"{sorted(_ALLOWED_INPUT_KEYS)}; received unexpected keys {unknown_keys}."
        )

    tensors: dict[str, Tensor] = {}
    for key, value in payload.items():
        if key in _FLOAT_INPUT_KEYS:
            tensors[key] = torch.as_tensor(value, dtype=torch.float32)
        elif key in _BOOL_INPUT_KEYS:
            tensors[key] = torch.as_tensor(value, dtype=torch.bool)
        elif key in _LONG_INPUT_KEYS:
            tensors[key] = torch.as_tensor(value, dtype=torch.long)
    return tensors


def build_demo_inputs(
    module_name: str,
    config: GRABConfig,
    *,
    seed: int = 7,
    batch_size: int = 4,
    seq_len: int = 3,
    demo_name: str = "default",
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Build deterministic synthetic inputs for the requested torch module."""

    module_name = _canonicalize_module_name(module_name)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if seq_len <= 0:
        raise ValueError("seq_len must be positive.")

    if module_name == "hs":
        resolved_demo = _resolve_demo_name(module_name, demo_name)
        return _build_hs_demo_inputs(config, seed=seed, batch_size=batch_size, seq_len=seq_len), {
            "source": "demo",
            "demo_name": resolved_demo,
            "seed": seed,
        }
    if module_name == "cs":
        resolved_demo = _resolve_demo_name(module_name, demo_name)
        return _build_cs_demo_inputs(config, seed=seed, batch_size=batch_size, seq_len=seq_len), {
            "source": "demo",
            "demo_name": resolved_demo,
            "seed": seed,
        }

    resolved_demo = _resolve_demo_name(module_name, demo_name)
    return _build_hybrid_demo_inputs(config, seed=seed, batch_size=batch_size, seq_len=seq_len), {
        "source": "demo",
        "demo_name": resolved_demo,
        "seed": seed,
    }


def run_torch_experiment(
    module_name: str,
    config: GRABConfig,
    inputs: Mapping[str, Tensor],
    *,
    input_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a torch GRAB experiment and return a machine-readable report."""

    module_name = _canonicalize_module_name(module_name)
    prepared_inputs = _prepare_inputs(inputs)

    with torch.inference_mode():
        if module_name == "hs":
            required_keys = {"x", "memory"}
            _require_input_keys(module_name, prepared_inputs, required_keys)
            model = HSGRAB(config).eval()
            hidden, metrics = model(
                prepared_inputs["x"],
                prepared_inputs["memory"],
                anchor=prepared_inputs.get("anchor"),
                mask=prepared_inputs.get("mask"),
                memory_mask=prepared_inputs.get("memory_mask"),
            )
            outputs = {"hidden": hidden}
        elif module_name == "cs":
            required_keys = {"base_logits", "mark_signal"}
            _require_input_keys(module_name, prepared_inputs, required_keys)
            model = CSGRAB(config).eval()
            coeffs, logits, metrics = model(
                prepared_inputs["base_logits"],
                prepared_inputs["mark_signal"],
                mask=prepared_inputs.get("mask"),
            )
            outputs = {"coeffs": coeffs, "logits": logits}
        else:
            required_keys = {"x", "memory", "base_logits", "mark_signal"}
            _require_input_keys(module_name, prepared_inputs, required_keys)
            model = HybridGRAB(config).eval()
            hidden, coeffs, logits, metrics = model(
                prepared_inputs["x"],
                prepared_inputs["memory"],
                prepared_inputs["base_logits"],
                prepared_inputs["mark_signal"],
                anchor=prepared_inputs.get("anchor"),
                mask=prepared_inputs.get("mask"),
                memory_mask=prepared_inputs.get("memory_mask"),
            )
            outputs = {"hidden": hidden, "coeffs": coeffs, "logits": logits}

    report = {
        "module": module_name,
        "config": config.to_dict(),
        "input_metadata": dict(input_metadata or {}),
        "input_summary": _summarize_inputs(prepared_inputs),
        "summary": _summarize_outputs(module_name, config, prepared_inputs, outputs, metrics),
        "outputs": metrics_to_python(outputs),
        "module_metrics": metrics_to_python(metrics),
    }
    return report


def render_experiment_markdown(report: Mapping[str, Any]) -> str:
    """Render a compact Markdown summary for a torch experiment report."""

    metadata = report.get("input_metadata", {})
    summary = report["summary"]
    input_summary = report["input_summary"]

    lines = [
        "# GRAB Experiment Report",
        "",
        f"Module: `{report['module']}`",
        f"Input source: `{metadata.get('source', 'unknown')}`",
    ]
    if "demo_name" in metadata:
        lines.append(f"Demo input: `{metadata['demo_name']}`")
    if "seed" in metadata:
        lines.append(f"Seed: `{metadata['seed']}`")

    lines.extend(
        [
            "",
            "## Summary",
            "",
        ]
    )
    for key, value in summary.items():
        lines.append(f"- {key.replace('_', ' ')}: `{value}`")

    lines.extend(
        [
            "",
            "## Inputs",
            "",
        ]
    )
    for key, value in input_summary.items():
        lines.append(f"- {key.replace('_', ' ')}: `{value}`")

    lines.extend(
        [
            "",
            "## Config",
            "",
            "```json",
            json.dumps(report["config"], indent=2, sort_keys=True),
            "```",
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
                "YAML inputs require PyYAML. Install it directly or use the `grab[runner]` extra."
            )
        data = yaml.safe_load(payload_text)
    else:
        raise ValueError(
            f"Unsupported file extension {suffix!r}; expected .json, .yaml, or .yml."
        )

    if not isinstance(data, Mapping):
        raise ValueError(f"Expected a mapping at the top level of {path}.")
    return dict(data)


def _canonicalize_module_name(module_name: str) -> str:
    """Validate and normalize a module name."""

    canonical = module_name.lower()
    if canonical not in _RUNNER_MODULES:
        raise ValueError(f"module_name must be one of {sorted(_RUNNER_MODULES)}.")
    return canonical


def _resolve_demo_name(module_name: str, demo_name: str) -> str:
    """Resolve a demo-input name for a specific module."""

    if demo_name == "default":
        return "routing_sharpening" if module_name == "cs" else "retrieval_with_distractors"

    allowed = {"retrieval_with_distractors", "routing_sharpening"}
    if demo_name not in allowed:
        raise ValueError(f"demo_name must be one of {sorted(allowed)} or 'default'.")
    if module_name == "cs" and demo_name != "routing_sharpening":
        raise ValueError("CSGRAB demo inputs must use 'routing_sharpening'.")
    if module_name in {"hs", "hybrid"} and demo_name != "retrieval_with_distractors":
        raise ValueError(f"{module_name} demo inputs must use 'retrieval_with_distractors'.")
    return demo_name


def _prepare_inputs(inputs: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Convert supported input values to tensors with stable dtypes."""

    prepared: dict[str, Tensor] = {}
    for key, value in inputs.items():
        if key not in _ALLOWED_INPUT_KEYS:
            raise ValueError(
                "inputs may only contain keys from "
                f"{sorted(_ALLOWED_INPUT_KEYS)}; received {key!r}."
            )
        if key in _FLOAT_INPUT_KEYS:
            prepared[key] = torch.as_tensor(value, dtype=torch.float32)
        elif key in _BOOL_INPUT_KEYS:
            prepared[key] = torch.as_tensor(value, dtype=torch.bool)
        else:
            prepared[key] = torch.as_tensor(value, dtype=torch.long)
    return prepared


def _require_input_keys(
    module_name: str,
    inputs: Mapping[str, Tensor],
    required_keys: set[str],
) -> None:
    """Ensure a module received the inputs it requires."""

    missing = sorted(required_keys - set(inputs))
    if missing:
        raise ValueError(f"{module_name} experiments require input keys {missing}.")


def _build_memory_bank(config: GRABConfig, generator: torch.Generator) -> tuple[Tensor, Tensor]:
    """Build one true target prototype and distractor memories."""

    target = torch.zeros(config.hidden_dim, dtype=torch.float32)
    target[0] = 1.0

    if config.num_memories == 1:
        memory = target.unsqueeze(0)
    else:
        distractors = torch.randn(config.num_memories - 1, config.hidden_dim, generator=generator)
        distractors[:, 0] = 0.1 * distractors[:, 0]
        distractors = distractors - (distractors @ target).unsqueeze(-1) * target.unsqueeze(0)
        distractors = l2_normalize(distractors, eps=config.eps)
        memory = torch.cat([target.unsqueeze(0), distractors], dim=0)
    return memory, target


def _build_hs_demo_inputs(
    config: GRABConfig,
    *,
    seed: int,
    batch_size: int,
    seq_len: int,
) -> dict[str, Tensor]:
    """Build deterministic HS retrieval demo inputs."""

    generator = torch.Generator().manual_seed(seed)
    memory, target = _build_memory_bank(config, generator)
    x = target.view(1, 1, -1) + (0.35 * torch.randn(batch_size, seq_len, config.hidden_dim, generator=generator))
    x[..., 0] += 0.20
    x = l2_normalize(x, eps=config.eps)
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    if seq_len > 1:
        mask[:, -1] = False
    target_batch = target.view(1, 1, -1).expand(batch_size, seq_len, -1)
    labels = torch.zeros(batch_size, seq_len, dtype=torch.long)
    return {
        "x": x,
        "memory": memory,
        "mask": mask,
        "labels": labels,
        "target": target_batch,
    }


def _build_cs_demo_inputs(
    config: GRABConfig,
    *,
    seed: int,
    batch_size: int,
    seq_len: int,
) -> dict[str, Tensor]:
    """Build deterministic CS routing demo inputs."""

    generator = torch.Generator().manual_seed(seed)
    labels = torch.arange(batch_size * seq_len, dtype=torch.long).reshape(batch_size, seq_len) % config.num_memories
    base_logits = 0.03 * torch.randn(batch_size, seq_len, config.num_memories, generator=generator)
    base_logits[..., 0] += 0.12

    mark_signal = torch.full((batch_size, seq_len, config.num_memories), -0.12, dtype=torch.float32)
    mark_signal.scatter_(dim=-1, index=labels.unsqueeze(-1), value=0.48)

    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    if seq_len > 1:
        mask[:, -1] = False

    return {
        "base_logits": base_logits,
        "mark_signal": mark_signal,
        "mask": mask,
        "labels": labels,
    }


def _build_hybrid_demo_inputs(
    config: GRABConfig,
    *,
    seed: int,
    batch_size: int,
    seq_len: int,
) -> dict[str, Tensor]:
    """Build deterministic Hybrid retrieval demo inputs."""

    generator = torch.Generator().manual_seed(seed)
    memory, target = _build_memory_bank(config, generator)
    x = memory[0].view(1, 1, -1) + (0.42 * torch.randn(batch_size, seq_len, config.hidden_dim, generator=generator))
    x[..., 0] += 0.18
    x = l2_normalize(x, eps=config.eps)

    base_logits = torch.full((batch_size, seq_len, config.num_memories), -0.05, dtype=torch.float32)
    base_logits[..., 0] = 0.05
    base_logits = base_logits + (0.01 * torch.randn(batch_size, seq_len, config.num_memories, generator=generator))

    mark_signal = torch.full((batch_size, seq_len, config.num_memories), -0.20, dtype=torch.float32)
    mark_signal[..., 0] = 1.0

    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    if seq_len > 1:
        mask[:, -1] = False

    target_batch = target.view(1, 1, -1).expand(batch_size, seq_len, -1)
    labels = torch.zeros(batch_size, seq_len, dtype=torch.long)
    return {
        "x": x,
        "memory": memory,
        "base_logits": base_logits,
        "mark_signal": mark_signal,
        "mask": mask,
        "labels": labels,
        "target": target_batch,
    }


def _summarize_inputs(inputs: Mapping[str, Tensor]) -> dict[str, Any]:
    """Create a compact summary of tensor inputs."""

    summary: dict[str, Any] = {"input_keys": sorted(inputs)}
    for key, value in inputs.items():
        summary[f"{key}_shape"] = list(value.shape)
    if "mask" in inputs:
        summary["valid_token_count"] = int(inputs["mask"].sum().item())
    if "memory_mask" in inputs:
        summary["valid_memory_count"] = int(inputs["memory_mask"].sum().item())
    return summary


def _summarize_outputs(
    module_name: str,
    config: GRABConfig,
    inputs: Mapping[str, Tensor],
    outputs: Mapping[str, Tensor],
    metrics: Mapping[str, Tensor],
) -> dict[str, Any]:
    """Create a compact output summary for a module run."""

    if module_name == "hs":
        return _summarize_hs_outputs(config, inputs, outputs, metrics)
    if module_name == "cs":
        return _summarize_cs_outputs(config, inputs, outputs, metrics)
    return _summarize_hybrid_outputs(config, inputs, outputs, metrics)


def _summarize_hs_outputs(
    config: GRABConfig,
    inputs: Mapping[str, Tensor],
    outputs: Mapping[str, Tensor],
    metrics: Mapping[str, Tensor],
) -> dict[str, Any]:
    """Summarize HS outputs and metrics."""

    hidden = outputs["hidden"]
    summary = {
        "hidden_shape": list(hidden.shape),
        "output_norm_mean": _masked_mean(torch.linalg.vector_norm(hidden, dim=-1), inputs.get("mask")),
        "cosine_delta_mean": _masked_mean(metrics["cosine_delta"], inputs.get("mask")),
        "coeff_entropy_mean": _masked_mean(metrics["coeff_entropy"], inputs.get("mask")),
    }
    if "target" in inputs:
        input_cosine = (l2_normalize(inputs["x"]) * l2_normalize(inputs["target"])).sum(dim=-1)
        output_cosine = (l2_normalize(hidden) * l2_normalize(inputs["target"])).sum(dim=-1)
        summary["input_target_cosine_mean"] = _masked_mean(input_cosine, inputs.get("mask"))
        summary["output_target_cosine_mean"] = _masked_mean(output_cosine, inputs.get("mask"))
        summary["target_cosine_gain"] = summary["output_target_cosine_mean"] - summary["input_target_cosine_mean"]
    if "labels" in inputs:
        coeffs = metrics["coeffs"]
        if coeffs.ndim == 3 and coeffs.shape[1] == 1:
            coeffs = coeffs.squeeze(1)
        target_mass, target_accuracy = _routing_target_stats(coeffs, inputs["labels"], inputs.get("mask"))
        summary["target_mass_mean"] = target_mass
        summary["target_accuracy_mean"] = target_accuracy
    if "labels" in inputs and "memory" in inputs:
        summary.update(
            summarize_hidden_classification(
                hidden,
                inputs["memory"],
                inputs["labels"],
                beta=config.beta,
                mask=inputs.get("mask"),
                memory_mask=inputs.get("memory_mask"),
                eps=config.eps,
            )
        )
    return summary


def _summarize_cs_outputs(
    config: GRABConfig,
    inputs: Mapping[str, Tensor],
    outputs: Mapping[str, Tensor],
    metrics: Mapping[str, Tensor],
) -> dict[str, Any]:
    """Summarize CS outputs and metrics."""

    coeffs = outputs["coeffs"]
    summary = {
        "coeff_shape": list(coeffs.shape),
        "entropy_mean": _masked_mean(metrics["coeff_entropy"], inputs.get("mask")),
        "top_k_mass_mean": _masked_mean(metrics["top_k_mass"], inputs.get("mask")),
        "logit_norm_mean": _masked_mean(metrics["output_logit_norm"], inputs.get("mask")),
    }
    if "labels" in inputs:
        target_mass, target_accuracy = _routing_target_stats(coeffs, inputs["labels"], inputs.get("mask"))
        summary["target_mass_mean"] = target_mass
        summary["target_accuracy_mean"] = target_accuracy
        summary.update(
            summarize_classification_probabilities(
                coeffs,
                inputs["labels"],
                mask=inputs.get("mask"),
                eps=config.eps,
            )
        )
    return summary


def _summarize_hybrid_outputs(
    config: GRABConfig,
    inputs: Mapping[str, Tensor],
    outputs: Mapping[str, Tensor],
    metrics: Mapping[str, Tensor],
) -> dict[str, Any]:
    """Summarize Hybrid outputs and metrics."""

    hidden = outputs["hidden"]
    coeffs = outputs["coeffs"]
    summary = {
        "hidden_shape": list(hidden.shape),
        "coeff_shape": list(coeffs.shape),
        "hs_cosine_delta_mean": _masked_mean(metrics["hs_cosine_delta"], inputs.get("mask")),
        "cs_coeff_entropy_mean": _masked_mean(metrics["cs_coeff_entropy"], inputs.get("mask")),
        "hybrid_retrieval_norm_mean": _masked_mean(metrics["hybrid_retrieval_norm"], inputs.get("mask")),
    }
    if "target" in inputs:
        input_cosine = (l2_normalize(inputs["x"]) * l2_normalize(inputs["target"])).sum(dim=-1)
        output_cosine = (l2_normalize(hidden) * l2_normalize(inputs["target"])).sum(dim=-1)
        summary["input_target_cosine_mean"] = _masked_mean(input_cosine, inputs.get("mask"))
        summary["output_target_cosine_mean"] = _masked_mean(output_cosine, inputs.get("mask"))
        summary["target_cosine_gain"] = summary["output_target_cosine_mean"] - summary["input_target_cosine_mean"]
    if "labels" in inputs:
        target_mass, target_accuracy = _routing_target_stats(coeffs, inputs["labels"], inputs.get("mask"))
        summary["target_mass_mean"] = target_mass
        summary["target_accuracy_mean"] = target_accuracy
    if "labels" in inputs and "memory" in inputs:
        summary.update(
            summarize_hidden_classification(
                hidden,
                inputs["memory"],
                inputs["labels"],
                beta=config.beta,
                mask=inputs.get("mask"),
                memory_mask=inputs.get("memory_mask"),
                eps=config.eps,
            )
        )
    return summary


def _masked_mean(values: Tensor, mask: Tensor | None) -> float:
    """Compute a mean over valid positions."""

    if mask is None:
        return float(values.float().mean().item())
    valid_values = values[mask]
    if valid_values.numel() == 0:
        return 0.0
    return float(valid_values.float().mean().item())


def _routing_target_stats(
    coeffs: Tensor,
    labels: Tensor,
    mask: Tensor | None,
) -> tuple[float, float]:
    """Compute target routing mass and accuracy for CS or Hybrid outputs."""

    if coeffs.ndim == 2:
        target_mass = coeffs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
        target_accuracy = coeffs.argmax(dim=-1) == labels
        return _masked_mean(target_mass, mask), _masked_mean(target_accuracy.to(dtype=coeffs.dtype), mask)

    target_mass = coeffs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    target_accuracy = coeffs.argmax(dim=-1) == labels
    return _masked_mean(target_mass, mask), _masked_mean(target_accuracy.to(dtype=coeffs.dtype), mask)


__all__ = [
    "build_demo_inputs",
    "load_grab_config_file",
    "load_torch_experiment_inputs",
    "render_experiment_markdown",
    "run_torch_experiment",
]
