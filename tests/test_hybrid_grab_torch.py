from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from grab_torch import GRABConfig, HybridGRAB


def _normalize(x: torch.Tensor) -> torch.Tensor:
    """Normalize vectors along the final axis for deterministic tests."""

    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def test_hybrid_grab_improves_retrieval_with_distractors_and_prefixes_metrics() -> None:
    """HybridGRAB should sharpen coefficients and improve cosine to the true target."""

    target = torch.tensor([1.0, 0.0, 0.0, 0.0])
    distractors = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.70710677, 0.70710677, 0.0],
        ]
    )
    memory = torch.cat([target.unsqueeze(0), distractors], dim=0)

    x = _normalize(
        torch.tensor(
            [
                [[0.55, 0.55, 0.45, 0.00]],
                [[0.60, 0.40, 0.45, 0.25]],
                [[0.50, 0.35, 0.40, 0.45]],
            ]
        )
    )
    base_logits = torch.tensor(
        [
            [[0.10, 0.08, 0.05, 0.04, 0.03]],
            [[0.10, 0.08, 0.05, 0.04, 0.03]],
            [[0.10, 0.08, 0.05, 0.04, 0.03]],
        ],
        dtype=torch.float32,
    )
    mark_signal = torch.tensor(
        [
            [[1.0, -0.2, -0.2, -0.2, -0.2]],
            [[1.0, -0.2, -0.2, -0.2, -0.2]],
            [[1.0, -0.2, -0.2, -0.2, -0.2]],
        ],
        dtype=torch.float32,
    )
    target_batch = target.view(1, 1, -1).expand_as(x)

    model = HybridGRAB(
        GRABConfig(
            hidden_dim=4,
            num_memories=5,
            num_steps=1,
            eta=1.0,
            lambda_base=1.0,
            tau=0.0,
            beta=8.0,
            temperature=0.7,
            gate_init=1.0,
        )
    )
    output, coeffs, logits, metrics = model(x, memory, base_logits, mark_signal)

    baseline_cosine = (x * target_batch).sum(dim=-1)
    updated_cosine = (output * target_batch).sum(dim=-1)
    baseline_coeffs = torch.softmax(base_logits, dim=-1)

    assert output.shape == x.shape
    assert coeffs.shape == base_logits.shape
    assert logits.shape == base_logits.shape
    assert updated_cosine.mean() > baseline_cosine.mean()
    assert coeffs[..., 0].mean() > baseline_coeffs[..., 0].mean()
    assert metrics["hybrid_coeffs"].shape == coeffs.shape
    assert "cs_coeff_entropy" in metrics
    assert "hs_output_norm" in metrics
    assert "coeff_entropy" not in metrics
