from __future__ import annotations

import json
import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
TEMP_ROOT = REPO_ROOT / ".pytest_tmp"
TEMP_ROOT.mkdir(exist_ok=True)

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
JAX_AVAILABLE = importlib.util.find_spec("jax") is not None

if TORCH_AVAILABLE:
    import torch

    from grab_torch import GRABConfig as TorchGRABConfig
    from grab_torch import metrics_to_python as torch_metrics_to_python
    from grab_torch import save_metrics_json as save_torch_metrics_json
else:
    torch = None
    TorchGRABConfig = None
    torch_metrics_to_python = None
    save_torch_metrics_json = None

if JAX_AVAILABLE:
    import jax.numpy as jnp

    from grab_jax import GRABConfig as JaxGRABConfig
    from grab_jax import metrics_to_python as jax_metrics_to_python
    from grab_jax import save_metrics_json as save_jax_metrics_json
else:
    jnp = None
    JaxGRABConfig = None
    jax_metrics_to_python = None
    save_jax_metrics_json = None


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires torch backend")
def test_torch_config_serialization_roundtrip() -> None:
    """Torch configs should round-trip through dict and JSON serialization."""

    config = TorchGRABConfig(
        hidden_dim=8,
        num_memories=5,
        num_steps=3,
        gate_init=0.3,
        temperature=0.7,
        top_k=2,
        anchor_mode="prev_state",
    )
    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
        path = Path(temp_dir) / "torch_config.json"

        assert TorchGRABConfig.from_dict(config.to_dict()) == config
        assert TorchGRABConfig.from_json(config.to_json()) == config

        config.save_json(path)
        payload = json.loads(path.read_text(encoding="utf-8"))

        assert payload["anchor_mode"] == "previous_layer"
        assert TorchGRABConfig.load_json(path) == config


@pytest.mark.skipif(not JAX_AVAILABLE, reason="requires jax backend")
def test_jax_config_serialization_roundtrip() -> None:
    """JAX configs should round-trip through dict and JSON serialization."""

    config = JaxGRABConfig(
        hidden_dim=6,
        num_memories=4,
        num_steps=2,
        eta=1.5,
        tau=0.25,
        gate_init=0.6,
        anchor_mode="prev_state",
    )
    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
        path = Path(temp_dir) / "jax_config.json"

        assert JaxGRABConfig.from_dict(config.to_dict()) == config
        assert JaxGRABConfig.from_json(config.to_json()) == config

        config.save_json(path)
        payload = json.loads(path.read_text(encoding="utf-8"))

        assert payload["anchor_mode"] == "previous_layer"
        assert JaxGRABConfig.load_json(path) == config


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="requires torch backend")
def test_torch_metrics_json_export_is_machine_readable() -> None:
    """Torch metrics export should preserve nested numeric content in JSON form."""

    metrics = {
        "loss": torch.tensor(1.25),
        "curve": torch.tensor([[0.1, 0.2], [0.3, 0.4]], dtype=torch.float32),
        "mask": torch.tensor([True, False]),
        "nested": {"count": torch.tensor(2)},
    }
    metadata = {"backend": "torch", "seed": 7}

    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
        path = Path(temp_dir) / "torch_metrics.json"

        save_torch_metrics_json(metrics, path, metadata=metadata)
        payload = json.loads(path.read_text(encoding="utf-8"))

        assert payload["metadata"] == metadata
        assert payload["metrics"]["loss"] == pytest.approx(1.25)
        assert payload["metrics"]["mask"] == [True, False]
        assert payload["metrics"]["nested"] == {"count": 2}
        np.testing.assert_allclose(
            payload["metrics"]["curve"],
            [[0.1, 0.2], [0.3, 0.4]],
            atol=1e-6,
            rtol=1e-6,
        )


@pytest.mark.skipif(not JAX_AVAILABLE, reason="requires jax backend")
def test_jax_metrics_json_export_is_machine_readable() -> None:
    """JAX metrics export should preserve nested numeric content in JSON form."""

    metrics = {
        "loss": jnp.asarray(0.75, dtype=jnp.float32),
        "curve": jnp.asarray([[0.2, 0.3], [0.4, 0.5]], dtype=jnp.float32),
        "mask": jnp.asarray([True, False]),
        "nested": {"count": jnp.asarray(3, dtype=jnp.int32)},
    }
    metadata = {"backend": "jax", "seed": 11}

    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
        path = Path(temp_dir) / "jax_metrics.json"

        save_jax_metrics_json(metrics, path, metadata=metadata)
        payload = json.loads(path.read_text(encoding="utf-8"))

        assert payload["metadata"] == metadata
        assert payload["metrics"]["loss"] == pytest.approx(0.75)
        assert payload["metrics"]["mask"] == [True, False]
        assert payload["metrics"]["nested"] == {"count": 3}
        np.testing.assert_allclose(
            payload["metrics"]["curve"],
            [[0.2, 0.3], [0.4, 0.5]],
            atol=1e-6,
            rtol=1e-6,
        )


CONVERTERS = []
if torch_metrics_to_python is not None:
    CONVERTERS.append(torch_metrics_to_python)
if jax_metrics_to_python is not None:
    CONVERTERS.append(jax_metrics_to_python)


@pytest.mark.parametrize("converter", CONVERTERS)
def test_metrics_to_python_rejects_unsupported_types(converter) -> None:
    """Unsupported metrics objects should raise a helpful error."""

    with pytest.raises(TypeError, match="Unsupported metrics value type"):
        converter(object())
