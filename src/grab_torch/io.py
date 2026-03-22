from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


def metrics_to_python(value: Any) -> Any:
    """Convert nested torch metrics into JSON-serializable Python objects."""

    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return value.item()
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): metrics_to_python(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [metrics_to_python(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"Unsupported metrics value type: {type(value)!r}.")


def save_metrics_json(
    metrics: Mapping[str, Any],
    path: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Write metrics and optional metadata to a JSON report."""

    payload: dict[str, Any] = {"metrics": metrics_to_python(metrics)}
    if metadata is not None:
        payload["metadata"] = metrics_to_python(metadata)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


__all__ = ["metrics_to_python", "save_metrics_json"]
