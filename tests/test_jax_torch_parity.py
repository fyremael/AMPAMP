from __future__ import annotations

import numpy as np
import pytest

jnp = pytest.importorskip("jax.numpy")
torch = pytest.importorskip("torch")

from grab_jax import CSGRAB as JaxCSGRAB
from grab_jax import GRABConfig as JaxGRABConfig
from grab_jax import HSGRAB as JaxHSGRAB
from grab_jax import HybridGRAB as JaxHybridGRAB
from grab_torch import CSGRAB as TorchCSGRAB
from grab_torch import GRABConfig as TorchGRABConfig
from grab_torch import HSGRAB as TorchHSGRAB
from grab_torch import HybridGRAB as TorchHybridGRAB


def _normalize(x: np.ndarray) -> np.ndarray:
    """Normalize vectors along the last dimension."""

    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), a_min=1e-8, a_max=None)


def _to_torch(x: np.ndarray | bool) -> torch.Tensor:
    """Convert a NumPy array to a torch tensor."""

    if isinstance(x, bool):
        return torch.tensor(x)
    if x.dtype == np.bool_:
        return torch.tensor(x, dtype=torch.bool)
    return torch.tensor(x, dtype=torch.float32)


def _to_numpy(value) -> np.ndarray:
    """Convert a JAX or torch value to NumPy."""

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def test_hs_grab_torch_jax_parity_on_seeded_toy_case() -> None:
    """Torch and JAX HS-GRAB should agree on a seeded toy example."""

    rng = np.random.default_rng(101)
    x = _normalize(rng.normal(size=(2, 2, 4)).astype(np.float32))
    memory = _normalize(rng.normal(size=(5, 4)).astype(np.float32))
    mask = np.array([[True, True], [True, False]])
    memory_mask = np.array([True, True, False, True, True])

    torch_config = TorchGRABConfig(
        hidden_dim=4,
        num_memories=5,
        num_steps=2,
        gate_init=0.75,
        beta=6.0,
        top_k=3,
    )
    jax_config = JaxGRABConfig(
        hidden_dim=4,
        num_memories=5,
        num_steps=2,
        gate_init=0.75,
        beta=6.0,
        top_k=3,
    )

    torch_model = TorchHSGRAB(torch_config)
    jax_model = JaxHSGRAB(jax_config)

    torch_output, torch_metrics = torch_model(
        _to_torch(x),
        _to_torch(memory),
        mask=_to_torch(mask),
        memory_mask=_to_torch(memory_mask),
    )
    jax_output, jax_metrics = jax_model(
        jnp.asarray(x),
        jnp.asarray(memory),
        mask=jnp.asarray(mask),
        memory_mask=jnp.asarray(memory_mask),
    )

    np.testing.assert_allclose(_to_numpy(torch_output), _to_numpy(jax_output), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        _to_numpy(torch_metrics["coeffs"]),
        _to_numpy(jax_metrics["coeffs"]),
        atol=1e-5,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        _to_numpy(torch_metrics["output_norm"]),
        _to_numpy(jax_metrics["output_norm"]),
        atol=1e-5,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        _to_numpy(torch_metrics["cosine_delta"]),
        _to_numpy(jax_metrics["cosine_delta"]),
        atol=1e-5,
        rtol=1e-5,
    )


def test_cs_grab_torch_jax_parity_on_seeded_toy_case() -> None:
    """Torch and JAX CS-GRAB should agree on a seeded toy example."""

    rng = np.random.default_rng(202)
    base_logits = rng.normal(size=(2, 3, 4)).astype(np.float32)
    mark_signal = rng.normal(size=(2, 3, 4)).astype(np.float32)
    mask = np.array([[True, True, False], [True, False, True]])

    torch_config = TorchGRABConfig(
        hidden_dim=4,
        num_memories=4,
        num_steps=2,
        eta=1.0,
        lambda_base=1.0,
        tau=1.5,
        temperature=0.8,
        use_entropy_reg=True,
        entropy_reg_weight=0.5,
        use_load_balance_reg=True,
        load_balance_reg_weight=1.0,
    )
    jax_config = JaxGRABConfig(
        hidden_dim=4,
        num_memories=4,
        num_steps=2,
        eta=1.0,
        lambda_base=1.0,
        tau=1.5,
        temperature=0.8,
        use_entropy_reg=True,
        entropy_reg_weight=0.5,
        use_load_balance_reg=True,
        load_balance_reg_weight=1.0,
    )

    torch_model = TorchCSGRAB(torch_config)
    jax_model = JaxCSGRAB(jax_config)

    torch_coeffs, torch_logits, torch_metrics = torch_model(
        _to_torch(base_logits),
        _to_torch(mark_signal),
        mask=_to_torch(mask),
    )
    jax_coeffs, jax_logits, jax_metrics = jax_model(
        jnp.asarray(base_logits),
        jnp.asarray(mark_signal),
        mask=jnp.asarray(mask),
    )

    np.testing.assert_allclose(_to_numpy(torch_coeffs), _to_numpy(jax_coeffs), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(_to_numpy(torch_logits), _to_numpy(jax_logits), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        _to_numpy(torch_metrics["router_load"]),
        _to_numpy(jax_metrics["router_load"]),
        atol=1e-5,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        _to_numpy(torch_metrics["coeff_entropy"]),
        _to_numpy(jax_metrics["coeff_entropy"]),
        atol=1e-5,
        rtol=1e-5,
    )


def test_hybrid_grab_torch_jax_parity_on_seeded_toy_case() -> None:
    """Torch and JAX HybridGRAB should agree on a seeded toy example."""

    rng = np.random.default_rng(303)
    x = _normalize(rng.normal(size=(2, 1, 4)).astype(np.float32))
    memory = _normalize(rng.normal(size=(5, 4)).astype(np.float32))
    base_logits = rng.normal(size=(2, 1, 5)).astype(np.float32)
    mark_signal = rng.normal(size=(2, 1, 5)).astype(np.float32)
    memory_mask = np.array([True, True, False, True, True])

    torch_config = TorchGRABConfig(
        hidden_dim=4,
        num_memories=5,
        num_steps=1,
        eta=1.0,
        lambda_base=1.0,
        tau=0.5,
        temperature=0.9,
        gate_init=1.0,
    )
    jax_config = JaxGRABConfig(
        hidden_dim=4,
        num_memories=5,
        num_steps=1,
        eta=1.0,
        lambda_base=1.0,
        tau=0.5,
        temperature=0.9,
        gate_init=1.0,
    )

    torch_model = TorchHybridGRAB(torch_config)
    jax_model = JaxHybridGRAB(jax_config)

    torch_hidden, torch_coeffs, torch_logits, torch_metrics = torch_model(
        _to_torch(x),
        _to_torch(memory),
        _to_torch(base_logits),
        _to_torch(mark_signal),
        memory_mask=_to_torch(memory_mask),
    )
    jax_hidden, jax_coeffs, jax_logits, jax_metrics = jax_model(
        jnp.asarray(x),
        jnp.asarray(memory),
        jnp.asarray(base_logits),
        jnp.asarray(mark_signal),
        memory_mask=jnp.asarray(memory_mask),
    )

    np.testing.assert_allclose(_to_numpy(torch_hidden), _to_numpy(jax_hidden), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(_to_numpy(torch_coeffs), _to_numpy(jax_coeffs), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(_to_numpy(torch_logits), _to_numpy(jax_logits), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        _to_numpy(torch_metrics["hybrid_coeffs"]),
        _to_numpy(jax_metrics["hybrid_coeffs"]),
        atol=1e-5,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        _to_numpy(torch_metrics["hybrid_retrieval_norm"]),
        _to_numpy(jax_metrics["hybrid_retrieval_norm"]),
        atol=1e-5,
        rtol=1e-5,
    )


def test_hs_grab_torch_jax_bilinear_parity_with_explicit_weight() -> None:
    """Torch and JAX should agree on the bilinear scorer path with matched weights."""

    rng = np.random.default_rng(404)
    x = _normalize(rng.normal(size=(2, 2, 4)).astype(np.float32))
    memory = _normalize(rng.normal(size=(5, 4)).astype(np.float32))
    anchor = _normalize(rng.normal(size=(2, 2, 4)).astype(np.float32))
    weight = rng.normal(size=(4, 4)).astype(np.float32)

    torch_config = TorchGRABConfig(
        hidden_dim=4,
        num_memories=5,
        num_steps=2,
        beta=4.0,
        gate_init=0.6,
        anchor_mode="external",
        scorer="bilinear",
    )
    jax_config = JaxGRABConfig(
        hidden_dim=4,
        num_memories=5,
        num_steps=2,
        beta=4.0,
        gate_init=0.6,
        anchor_mode="external",
        scorer="bilinear",
    )

    torch_model = TorchHSGRAB(torch_config)
    torch_model.bilinear_weight.data.copy_(torch.tensor(weight, dtype=torch.float32))
    jax_model = JaxHSGRAB(jax_config, bilinear_weight=jnp.asarray(weight))

    torch_output, torch_metrics = torch_model(
        _to_torch(x),
        _to_torch(memory),
        anchor=_to_torch(anchor),
    )
    jax_output, jax_metrics = jax_model(
        jnp.asarray(x),
        jnp.asarray(memory),
        anchor=jnp.asarray(anchor),
    )

    np.testing.assert_allclose(_to_numpy(torch_output), _to_numpy(jax_output), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        _to_numpy(torch_metrics["scores"]),
        _to_numpy(jax_metrics["scores"]),
        atol=1e-5,
        rtol=1e-5,
    )


def test_hs_grab_torch_jax_mlp_parity_with_explicit_parameters() -> None:
    """Torch and JAX should agree on the MLP scorer path with matched parameters."""

    rng = np.random.default_rng(505)
    x = _normalize(rng.normal(size=(2, 1, 3)).astype(np.float32))
    memory = _normalize(rng.normal(size=(4, 3)).astype(np.float32))
    anchor = _normalize(rng.normal(size=(2, 1, 3)).astype(np.float32))

    torch_config = TorchGRABConfig(
        hidden_dim=3,
        num_memories=4,
        num_steps=1,
        beta=2.5,
        gate_init=0.9,
        anchor_mode="external",
        scorer="mlp",
        scorer_hidden_dim=2,
    )
    jax_config = JaxGRABConfig(
        hidden_dim=3,
        num_memories=4,
        num_steps=1,
        beta=2.5,
        gate_init=0.9,
        anchor_mode="external",
        scorer="mlp",
        scorer_hidden_dim=2,
    )

    torch_model = TorchHSGRAB(torch_config)
    first_layer = torch_model.scorer_mlp[0]
    second_layer = torch_model.scorer_mlp[2]
    first_layer.weight.data.copy_(
        torch.tensor([[0.8, -0.2, 0.1, 0.4, 0.3, -0.1], [-0.3, 0.6, 0.2, 0.1, -0.5, 0.7]])
    )
    first_layer.bias.data.copy_(torch.tensor([0.05, -0.1], dtype=torch.float32))
    second_layer.weight.data.copy_(torch.tensor([[1.1, -0.4]], dtype=torch.float32))
    second_layer.bias.data.copy_(torch.tensor([0.2], dtype=torch.float32))

    scorer_params = {
        "w1": first_layer.weight.detach().cpu().numpy().T,
        "b1": first_layer.bias.detach().cpu().numpy(),
        "w2": second_layer.weight.detach().cpu().numpy().T,
        "b2": second_layer.bias.detach().cpu().numpy(),
    }
    jax_model = JaxHSGRAB(
        jax_config,
        scorer_params={name: jnp.asarray(value) for name, value in scorer_params.items()},
    )

    torch_output, torch_metrics = torch_model(
        _to_torch(x),
        _to_torch(memory),
        anchor=_to_torch(anchor),
    )
    jax_output, jax_metrics = jax_model(
        jnp.asarray(x),
        jnp.asarray(memory),
        anchor=jnp.asarray(anchor),
    )

    np.testing.assert_allclose(_to_numpy(torch_output), _to_numpy(jax_output), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        _to_numpy(torch_metrics["scores"]),
        _to_numpy(jax_metrics["scores"]),
        atol=1e-5,
        rtol=1e-5,
    )


def test_hs_grab_torch_jax_learned_anchor_and_gate_parity() -> None:
    """Torch and JAX should agree when using explicit learned-anchor and learnable-gate parameters."""

    x = _normalize(np.array([[[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]], dtype=np.float32))
    memory = _normalize(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32))
    learned_anchor = _normalize(np.array([0.0, 1.0, 0.0], dtype=np.float32))
    gate_parameter = np.array(0.0, dtype=np.float32)

    torch_config = TorchGRABConfig(
        hidden_dim=3,
        num_memories=2,
        num_steps=1,
        gate_init=0.1,
        learnable_gate=True,
        anchor_mode="learned",
    )
    jax_config = JaxGRABConfig(
        hidden_dim=3,
        num_memories=2,
        num_steps=1,
        gate_init=0.1,
        learnable_gate=True,
        anchor_mode="learned",
    )

    torch_model = TorchHSGRAB(torch_config)
    torch_model.learned_anchor.data.copy_(torch.tensor(learned_anchor, dtype=torch.float32))
    torch_model.gate_parameter.data.copy_(torch.tensor(gate_parameter, dtype=torch.float32))
    jax_model = JaxHSGRAB(
        jax_config,
        learned_anchor=jnp.asarray(learned_anchor),
        gate_parameter=jnp.asarray(gate_parameter),
    )

    torch_output, torch_metrics = torch_model(
        _to_torch(x),
        _to_torch(memory),
        memory_mask=_to_torch(np.array([True, False])),
    )
    jax_output, jax_metrics = jax_model(
        jnp.asarray(x),
        jnp.asarray(memory),
        memory_mask=jnp.asarray(np.array([True, False])),
    )

    np.testing.assert_allclose(_to_numpy(torch_output), _to_numpy(jax_output), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        _to_numpy(torch_metrics["anchor"]),
        _to_numpy(jax_metrics["anchor"]),
        atol=1e-5,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        _to_numpy(torch_metrics["gate_alpha"]),
        _to_numpy(jax_metrics["gate_alpha"]),
        atol=1e-5,
        rtol=1e-5,
    )
