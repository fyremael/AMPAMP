from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from grab_torch import GRABConfig, HSGRAB


def _normalize(x: torch.Tensor) -> torch.Tensor:
    """Normalize vectors along the last dimension for deterministic tests."""

    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def test_hs_grab_preserves_shapes_and_metrics_for_shared_and_batched_memory() -> None:
    """HS-GRAB should preserve the input shape and emit retrieval metrics."""

    torch.manual_seed(3)
    batch_size, seq_len, hidden_dim, num_memories = 2, 3, 4, 5
    x = _normalize(torch.randn(batch_size, seq_len, hidden_dim))
    shared_memory = _normalize(torch.randn(num_memories, hidden_dim))
    batched_memory = _normalize(torch.randn(batch_size, num_memories, hidden_dim))

    config = GRABConfig(
        hidden_dim=hidden_dim,
        num_memories=num_memories,
        num_steps=1,
        gate_init=0.75,
    )
    model = HSGRAB(config)

    shared_output, shared_metrics = model(x, shared_memory)
    batched_output, batched_metrics = model(x, batched_memory)

    assert shared_output.shape == x.shape
    assert batched_output.shape == x.shape
    assert shared_metrics["scores"].shape == (batch_size, seq_len, num_memories)
    assert shared_metrics["coeffs"].shape == (batch_size, seq_len, num_memories)
    assert shared_metrics["router_load"].shape == (batch_size, num_memories)
    assert batched_metrics["scores"].shape == (batch_size, seq_len, num_memories)
    assert torch.allclose(
        shared_metrics["output_norm"],
        torch.ones_like(shared_metrics["output_norm"]),
        atol=1e-5,
        rtol=1e-5,
    )
    assert torch.allclose(
        batched_metrics["output_norm"],
        torch.ones_like(batched_metrics["output_norm"]),
        atol=1e-5,
        rtol=1e-5,
    )


def test_hs_grab_recurrent_mode_returns_per_step_metrics() -> None:
    """Recurrent HS-GRAB should stack per-step metrics across the step axis."""

    torch.manual_seed(5)
    batch_size, seq_len, hidden_dim, num_memories = 2, 2, 3, 4
    x = _normalize(torch.randn(batch_size, seq_len, hidden_dim))
    memory = _normalize(torch.randn(num_memories, hidden_dim))

    config = GRABConfig(
        hidden_dim=hidden_dim,
        num_memories=num_memories,
        num_steps=3,
        gate_init=0.5,
    )
    model = HSGRAB(config)
    output, metrics = model(x, memory)

    assert output.shape == x.shape
    assert metrics["step_output_norm"].shape == (3, batch_size, seq_len)
    assert metrics["step_coeffs"].shape == (3, batch_size, seq_len, num_memories)
    assert metrics["step_router_load"].shape == (3, batch_size, num_memories)
    assert int(metrics["num_steps"].item()) == 3
    assert torch.isfinite(metrics["step_output_norm"]).all()


def test_hs_grab_respects_token_and_memory_masks() -> None:
    """Token masks should freeze outputs and memory masks should restrict retrieval."""

    target = torch.tensor([1.0, 0.0, 0.0])
    distractor = torch.tensor([0.0, 1.0, 0.0])
    filler = torch.tensor([0.0, 0.0, 1.0])

    x = _normalize(
        torch.tensor(
            [
                [
                    [0.8, 0.6, 0.0],
                    [0.0, 0.4, 0.9],
                ]
            ]
        )
    )
    memory = torch.stack([target, distractor])
    anchor = x.clone()
    mask = torch.tensor([[True, False]])
    config = GRABConfig(
        hidden_dim=3,
        num_memories=2,
        num_steps=1,
        gate_init=1.0,
        anchor_mode="external",
    )
    model = HSGRAB(config)

    output, metrics = model(x, memory, anchor=anchor, mask=mask, memory_mask=torch.tensor([True, False]))
    blocked_output, _ = model(
        x[:, :1],
        memory,
        anchor=x[:, :1],
        memory_mask=torch.tensor([False, True]),
    )

    assert torch.allclose(output[0, 0], target, atol=1e-5, rtol=1e-5)
    assert torch.allclose(output[0, 1], x[0, 1], atol=1e-5, rtol=1e-5)
    assert torch.allclose(blocked_output[0, 0], distractor, atol=1e-5, rtol=1e-5)
    assert torch.allclose(metrics["coeffs"][0, 1], torch.zeros(2), atol=1e-6, rtol=1e-6)


def test_hs_grab_improves_retrieval_under_distractors() -> None:
    """A single-token HS-GRAB step should move closer to the matching memory."""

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
                [[1.0, 0.35, 0.15, 0.0]],
                [[1.0, 0.2, 0.25, 0.1]],
                [[1.0, 0.1, 0.3, 0.2]],
            ]
        )
    )
    target_batch = target.view(1, 1, -1).expand_as(x)

    config = GRABConfig(
        hidden_dim=4,
        num_memories=5,
        num_steps=1,
        beta=12.0,
        gate_init=1.0,
    )
    model = HSGRAB(config)
    output, metrics = model(x, memory)

    baseline_cosine = (x * target_batch).sum(dim=-1)
    updated_cosine = (output * target_batch).sum(dim=-1)

    assert updated_cosine.mean() > baseline_cosine.mean()
    assert metrics["top_k_mass"].mean() > 0.5
