from __future__ import annotations

import pytest
import torch


pytest.importorskip("torch")

from grab_torch import GRABConfig, MultiHeadHybridGRAB, ReScoredHybridGRAB, adapt_memory_bank
from grab_torch.benchmarks import _build_retrieval_case


def test_multi_head_hybrid_returns_stacked_head_metrics() -> None:
    """The experimental multi-head wrapper should preserve output shapes and expose head metrics."""

    case = _build_retrieval_case(batch_size=10, hidden_dim=8, num_memories=9, seed=19)
    model = MultiHeadHybridGRAB(
        GRABConfig(
            hidden_dim=8,
            num_memories=9,
            num_steps=2,
            eta=1.0,
            lambda_base=1.0,
            tau=0.25,
            temperature=0.35,
            gate_init=0.25,
            learnable_gate=True,
            anchor_mode="learned",
        ),
        num_heads=3,
        parameter_jitter_std=0.05,
        jitter_seed=11,
    )

    with torch.inference_mode():
        hidden, coeffs, logits, metrics = model(
            case["x"],
            case["memory"],
            case["base_logits"],
            case["mark_signal"],
        )

    assert hidden.shape == case["x"].shape
    assert coeffs.shape == case["base_logits"].shape
    assert logits.shape == case["base_logits"].shape
    assert metrics["head_hidden_stack"].shape == (3, *case["x"].shape)
    assert metrics["head_coeff_stack"].shape == (3, *case["base_logits"].shape)
    assert metrics["num_heads"].item() == 3
    assert metrics["head_diversity"].mean().item() > 0.0


def test_rescored_hybrid_improves_over_no_op_on_synthetic_retrieval_case() -> None:
    """Iterative re-scoring should still improve over the no-op baseline on the seeded case."""

    case = _build_retrieval_case(batch_size=24, hidden_dim=8, num_memories=9, seed=404)
    target = case["memory"][case["labels"]]
    model = ReScoredHybridGRAB(
        GRABConfig(
            hidden_dim=8,
            num_memories=9,
            num_steps=2,
            eta=1.0,
            lambda_base=1.0,
            tau=0.25,
            temperature=0.35,
            gate_init=0.5,
            anchor_mode="sequence_mean",
        ),
        rescore_weight=1.0,
    )

    with torch.inference_mode():
        hidden, coeffs, logits, metrics = model(
            case["x"],
            case["memory"],
            case["base_logits"],
            case["mark_signal"],
        )

    baseline_cosine = float((case["x"] * target).sum(dim=-1).mean().item())
    updated_cosine = float((hidden * target).sum(dim=-1).mean().item())

    assert hidden.shape == case["x"].shape
    assert coeffs.shape == case["base_logits"].shape
    assert logits.shape == case["base_logits"].shape
    assert updated_cosine > baseline_cosine
    assert metrics["step_rescore_scores"].shape[0] == 2
    assert metrics["step_cs_coeff_entropy"].shape[0] == 2
    assert metrics["step_hs_cosine_delta"].shape[0] == 2


def test_adapt_memory_bank_preserves_norm_and_moves_target_memory() -> None:
    """Memory adaptation should preserve normalization and move active entries toward assigned hidden states."""

    memory = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    hidden = torch.tensor(
        [
            [0.8, 0.6, 0.0],
            [0.9, 0.4, 0.0],
        ],
        dtype=torch.float32,
    )
    coeffs = torch.tensor(
        [
            [1.0, 0.0],
            [1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    target_direction = torch.tensor([0.88, 0.47, 0.0], dtype=torch.float32)
    target_direction = target_direction / target_direction.norm()

    updated_memory, metrics = adapt_memory_bank(memory, hidden, coeffs, momentum=0.5)

    original_cosine = float((memory[0] * target_direction).sum().item())
    updated_cosine = float((updated_memory[0] * target_direction).sum().item())

    assert updated_memory.shape == memory.shape
    assert torch.allclose(updated_memory.norm(dim=-1), torch.ones(2), atol=1e-5, rtol=1e-5)
    assert updated_cosine > original_cosine
    assert metrics["updated_entries"].item() == 1
