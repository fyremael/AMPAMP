from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from grab_torch import CSGRAB, GRABConfig


def test_cs_grab_outputs_valid_simplex_coefficients() -> None:
    """Valid tokens should map to simplex coefficients and masked tokens to zero."""

    torch.manual_seed(13)
    batch_size, seq_len, num_memories = 2, 3, 4
    base_logits = torch.randn(batch_size, seq_len, num_memories)
    mark_signal = torch.randn(batch_size, seq_len, num_memories)
    mask = torch.tensor([[True, True, False], [True, False, True]])

    model = CSGRAB(
        GRABConfig(
            hidden_dim=3,
            num_memories=num_memories,
            num_steps=2,
        )
    )
    coeffs, logits, metrics = model(base_logits, mark_signal, mask=mask)

    assert coeffs.shape == (batch_size, seq_len, num_memories)
    assert logits.shape == (batch_size, seq_len, num_memories)
    assert metrics["step_coeffs"].shape == (2, batch_size, seq_len, num_memories)
    assert torch.all(coeffs >= 0.0)
    assert torch.allclose(
        coeffs[mask].sum(dim=-1),
        torch.ones(mask.sum()),
        atol=1e-6,
        rtol=1e-6,
    )
    assert torch.allclose(
        coeffs[~mask],
        torch.zeros_like(coeffs[~mask]),
        atol=1e-6,
        rtol=1e-6,
    )


def test_cs_grab_lower_temperature_reduces_entropy() -> None:
    """Lower sharpening temperature should reduce coefficient entropy."""

    base_logits = torch.tensor(
        [
            [[0.8, 0.4, 0.1, -0.2], [0.6, 0.2, 0.0, -0.1]],
            [[0.7, 0.3, 0.1, -0.4], [0.5, 0.4, -0.1, -0.3]],
        ],
        dtype=torch.float32,
    )
    mark_signal = torch.zeros_like(base_logits)

    warm_model = CSGRAB(
        GRABConfig(
            hidden_dim=4,
            num_memories=4,
            num_steps=1,
            eta=0.0,
            lambda_base=1.0,
            tau=0.0,
            temperature=1.0,
        )
    )
    sharp_model = CSGRAB(
        GRABConfig(
            hidden_dim=4,
            num_memories=4,
            num_steps=1,
            eta=0.0,
            lambda_base=1.0,
            tau=0.0,
            temperature=0.5,
        )
    )

    warm_coeffs, _, warm_metrics = warm_model(base_logits, mark_signal)
    sharp_coeffs, _, sharp_metrics = sharp_model(base_logits, mark_signal)

    assert sharp_metrics["coeff_entropy"].mean() < warm_metrics["coeff_entropy"].mean()
    assert sharp_coeffs.max(dim=-1).values.mean() > warm_coeffs.max(dim=-1).values.mean()


def test_cs_grab_entropy_regularization_promotes_sharper_coefficients() -> None:
    """Entropy regularization should reduce entropy relative to the unregularized update."""

    base_logits = torch.tensor(
        [[[0.4, 0.2, 0.0, -0.1], [0.3, 0.1, 0.0, -0.2]]],
        dtype=torch.float32,
    )
    mark_signal = torch.tensor(
        [[[0.2, -0.1, -0.05, -0.05], [0.15, -0.05, -0.05, -0.05]]],
        dtype=torch.float32,
    )

    plain_model = CSGRAB(
        GRABConfig(
            hidden_dim=4,
            num_memories=4,
            num_steps=3,
            eta=1.0,
            lambda_base=1.0,
            tau=1.0,
            temperature=1.0,
        )
    )
    entropy_model = CSGRAB(
        GRABConfig(
            hidden_dim=4,
            num_memories=4,
            num_steps=3,
            eta=1.0,
            lambda_base=1.0,
            tau=4.0,
            temperature=1.0,
            use_entropy_reg=True,
            entropy_reg_weight=1.0,
        )
    )

    plain_coeffs, _, plain_metrics = plain_model(base_logits, mark_signal)
    entropy_coeffs, _, entropy_metrics = entropy_model(base_logits, mark_signal)

    assert entropy_metrics["coeff_entropy"].mean() < plain_metrics["coeff_entropy"].mean()
    assert entropy_coeffs.max(dim=-1).values.mean() > plain_coeffs.max(dim=-1).values.mean()


def test_cs_grab_sharpens_routing_on_synthetic_mark_signal() -> None:
    """Centered updates should increase top-1 mass on the marked target."""

    base_logits = torch.tensor(
        [
            [[0.10, 0.05, 0.00, -0.05], [0.12, 0.08, 0.02, -0.04]],
            [[0.08, 0.07, 0.01, -0.03], [0.15, 0.09, 0.00, -0.02]],
        ],
        dtype=torch.float32,
    )
    mark_signal = torch.tensor(
        [
            [[0.40, -0.10, -0.10, -0.20], [0.35, -0.05, -0.10, -0.20]],
            [[0.45, -0.15, -0.10, -0.20], [0.38, -0.08, -0.10, -0.20]],
        ],
        dtype=torch.float32,
    )
    baseline = torch.softmax(base_logits, dim=-1)

    model = CSGRAB(
        GRABConfig(
            hidden_dim=4,
            num_memories=4,
            num_steps=2,
            eta=1.0,
            lambda_base=1.0,
            tau=0.0,
            temperature=0.8,
        )
    )
    coeffs, _, metrics = model(base_logits, mark_signal)

    assert coeffs[..., 0].mean() > baseline[..., 0].mean()
    assert metrics["coeff_entropy"].mean() < (-(baseline * baseline.log()).sum(dim=-1)).mean()
    assert metrics["top_k_mass"].mean() > baseline.max(dim=-1).values.mean()


def test_cs_grab_load_balance_regularization_reduces_router_skew() -> None:
    """Load-balance regularization should pull router load toward uniformity."""

    base_logits = torch.tensor(
        [
            [
                [0.9, -0.3, -0.3],
                [1.0, -0.4, -0.4],
                [0.8, -0.2, -0.3],
                [0.95, -0.35, -0.25],
            ]
        ],
        dtype=torch.float32,
    )
    mark_signal = torch.tensor(
        [
            [
                [0.6, -0.2, -0.4],
                [0.5, -0.1, -0.4],
                [0.7, -0.2, -0.5],
                [0.6, -0.2, -0.4],
            ]
        ],
        dtype=torch.float32,
    )

    plain_model = CSGRAB(
        GRABConfig(
            hidden_dim=3,
            num_memories=3,
            num_steps=3,
            eta=1.0,
            lambda_base=1.0,
            tau=1.0,
            temperature=1.0,
        )
    )
    balanced_model = CSGRAB(
        GRABConfig(
            hidden_dim=3,
            num_memories=3,
            num_steps=3,
            eta=1.0,
            lambda_base=1.0,
            tau=1.0,
            temperature=1.0,
            use_load_balance_reg=True,
            load_balance_reg_weight=6.0,
        )
    )

    _, _, plain_metrics = plain_model(base_logits, mark_signal)
    _, _, balanced_metrics = balanced_model(base_logits, mark_signal)

    uniform = torch.full((3,), 1.0 / 3.0)
    plain_distance = torch.linalg.vector_norm(plain_metrics["router_load"][0] - uniform)
    balanced_distance = torch.linalg.vector_norm(balanced_metrics["router_load"][0] - uniform)

    assert balanced_distance < plain_distance
    assert balanced_metrics["top_k_mass"].mean() > (plain_metrics["top_k_mass"].mean() - 0.01)
