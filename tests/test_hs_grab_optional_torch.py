from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from grab_torch import GRABConfig, HSGRAB


def _normalize(x: torch.Tensor) -> torch.Tensor:
    """Normalize vectors along the final axis for deterministic tests."""

    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def test_hs_grab_bilinear_identity_matches_dot_scorer() -> None:
    """Identity bilinear scoring should match the default dot-product scorer."""

    torch.manual_seed(41)
    x = _normalize(torch.randn(2, 3, 4))
    memory = _normalize(torch.randn(5, 4))
    anchor = _normalize(torch.randn(2, 3, 4))

    dot_model = HSGRAB(
        GRABConfig(
            hidden_dim=4,
            num_memories=5,
            num_steps=2,
            beta=5.0,
            gate_init=0.8,
            anchor_mode="external",
            scorer="dot",
        )
    )
    bilinear_model = HSGRAB(
        GRABConfig(
            hidden_dim=4,
            num_memories=5,
            num_steps=2,
            beta=5.0,
            gate_init=0.8,
            anchor_mode="external",
            scorer="bilinear",
        )
    )
    bilinear_model.bilinear_weight.data.copy_(torch.eye(4))

    dot_output, dot_metrics = dot_model(x, memory, anchor=anchor)
    bilinear_output, bilinear_metrics = bilinear_model(x, memory, anchor=anchor)

    assert torch.allclose(bilinear_metrics["scores"], dot_metrics["scores"], atol=1e-6, rtol=1e-6)
    assert torch.allclose(bilinear_metrics["coeffs"], dot_metrics["coeffs"], atol=1e-6, rtol=1e-6)
    assert torch.allclose(bilinear_output, dot_output, atol=1e-6, rtol=1e-6)


def test_hs_grab_mlp_scorer_prefers_matching_memory() -> None:
    """A controlled MLP scorer should rank the matching memory highest."""

    x = _normalize(torch.tensor([[[1.0, 0.2, 0.0]]], dtype=torch.float32))
    target = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
    distractor = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
    memory = torch.stack([target, distractor])

    model = HSGRAB(
        GRABConfig(
            hidden_dim=3,
            num_memories=2,
            num_steps=1,
            beta=3.0,
            gate_init=1.0,
            anchor_mode="external",
            scorer="mlp",
            scorer_hidden_dim=1,
        )
    )
    first_layer = model.scorer_mlp[0]
    second_layer = model.scorer_mlp[2]
    first_layer.weight.data.zero_()
    first_layer.bias.data.zero_()
    first_layer.weight.data[0, 0] = 1.0
    first_layer.weight.data[0, 3] = 1.0
    second_layer.weight.data.fill_(1.0)
    second_layer.bias.data.zero_()

    _, metrics = model(x, memory, anchor=x)

    assert metrics["scores"][0, 0, 0] > metrics["scores"][0, 0, 1]
    assert metrics["coeffs"][0, 0, 0] > metrics["coeffs"][0, 0, 1]


def test_hs_grab_learned_anchor_mode_uses_parameter_when_anchor_missing() -> None:
    """Learned-anchor mode should fall back to the learned parameter without an external anchor."""

    x = _normalize(torch.tensor([[[1.0, 0.0, 0.0]]], dtype=torch.float32))
    memory = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
    learned_anchor = _normalize(torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32))

    model = HSGRAB(
        GRABConfig(
            hidden_dim=3,
            num_memories=2,
            num_steps=1,
            gate_init=1.0,
            anchor_mode="learned",
        )
    )
    model.learned_anchor.data.copy_(learned_anchor)

    output, metrics = model(x, memory, memory_mask=torch.tensor([True, False]))

    expected_anchor = learned_anchor.view(1, 1, -1)
    assert torch.allclose(metrics["anchor"], expected_anchor, atol=1e-6, rtol=1e-6)
    assert torch.allclose(output, expected_anchor, atol=1e-6, rtol=1e-6)


def test_hs_grab_learnable_gate_matches_fixed_gate_with_same_alpha() -> None:
    """A learnable gate should behave like a fixed gate when their alphas match."""

    x = _normalize(torch.tensor([[[1.0, 0.0, 0.0]]], dtype=torch.float32))
    memory = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    anchor = x.clone()

    learnable_model = HSGRAB(
        GRABConfig(
            hidden_dim=3,
            num_memories=2,
            num_steps=1,
            gate_init=0.1,
            use_gated_residual=True,
            learnable_gate=True,
            anchor_mode="external",
        )
    )
    fixed_model = HSGRAB(
        GRABConfig(
            hidden_dim=3,
            num_memories=2,
            num_steps=1,
            gate_init=0.5,
            use_gated_residual=True,
            learnable_gate=False,
            anchor_mode="external",
        )
    )
    learnable_model.gate_parameter.data.zero_()

    learnable_output, learnable_metrics = learnable_model(
        x,
        memory,
        anchor=anchor,
        memory_mask=torch.tensor([True, False]),
    )
    fixed_output, fixed_metrics = fixed_model(
        x,
        memory,
        anchor=anchor,
        memory_mask=torch.tensor([True, False]),
    )

    assert torch.allclose(learnable_output, fixed_output, atol=1e-6, rtol=1e-6)
    assert torch.allclose(learnable_metrics["gate_alpha"], fixed_metrics["gate_alpha"], atol=1e-6, rtol=1e-6)
    assert torch.allclose(
        learnable_metrics["gate_alpha"],
        torch.full_like(learnable_metrics["gate_alpha"], 0.5),
        atol=1e-6,
        rtol=1e-6,
    )
