from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from grab_torch import CSGRAB, GRABConfig, HSGRAB, HybridGRAB
from grab_torch.householder import apply_two_reflections as torch_apply_two_reflections

BACKEND_CASES = [
    (
        "torch",
        torch_apply_two_reflections,
        lambda x: torch.tensor(x, dtype=torch.float32),
        lambda x: x.detach().cpu().numpy(),
    )
]

try:
    import jax.numpy as jnp

    from grab_jax.householder import apply_two_reflections as jax_apply_two_reflections

    BACKEND_CASES.insert(
        0,
        ("jax", jax_apply_two_reflections, lambda x: jnp.asarray(x, dtype=jnp.float32), np.asarray),
    )
except ImportError:
    pass


def _normalize_torch(x: torch.Tensor) -> torch.Tensor:
    """Normalize vectors along the last dimension for deterministic tests."""

    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


@pytest.mark.parametrize(
    ("backend_name", "apply_two_reflections", "to_array", "to_numpy"),
    BACKEND_CASES,
)
def test_two_reflections_match_explicit_matrix_composition(
    backend_name: str,
    apply_two_reflections,
    to_array,
    to_numpy,
) -> None:
    """Two reflected applications should match explicit tiny matrix composition."""

    rng = np.random.default_rng(29)
    x = rng.normal(size=(3, 4)).astype(np.float32)
    u = rng.normal(size=(4,)).astype(np.float32)
    v = rng.normal(size=(4,)).astype(np.float32)

    output, _ = apply_two_reflections(to_array(x), to_array(u), to_array(v))

    u_unit = u / np.linalg.norm(u)
    v_unit = v / np.linalg.norm(v)
    identity = np.eye(4, dtype=np.float32)
    h_u = identity - (2.0 * np.outer(u_unit, u_unit))
    h_v = identity - (2.0 * np.outer(v_unit, v_unit))
    expected = (x @ h_u.T) @ h_v.T

    np.testing.assert_allclose(
        to_numpy(output),
        expected,
        atol=1e-5,
        rtol=1e-5,
        err_msg=f"{backend_name} output did not match explicit composition.",
    )


def test_hs_grab_skips_degenerate_mark_direction_safely() -> None:
    """When the retrieved direction matches the hidden state, the mark reflection is skipped."""

    x = _normalize_torch(torch.tensor([[[1.0, 0.0, 0.0]]]))
    memory = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    anchor = torch.tensor([0.0, 1.0, 0.0])

    model = HSGRAB(
        GRABConfig(
            hidden_dim=3,
            num_memories=2,
            num_steps=1,
            gate_init=1.0,
            anchor_mode="external",
        )
    )
    output, metrics = model(
        x,
        memory,
        anchor=anchor,
        memory_mask=torch.tensor([True, False]),
    )

    assert bool(metrics["skipped_mark"][0, 0].item())
    assert not bool(metrics["skipped_mix"][0, 0].item())
    assert torch.isfinite(output).all()
    assert torch.allclose(output[0, 0], anchor, atol=1e-5, rtol=1e-5)


def test_hs_grab_skips_degenerate_mix_direction_safely() -> None:
    """When the anchor matches the hidden state, the mix reflection is skipped."""

    x = _normalize_torch(torch.tensor([[[1.0, 0.0, 0.0]]]))
    target = torch.tensor([0.0, 1.0, 0.0])
    memory = torch.stack([target, torch.tensor([0.0, 0.0, 1.0])])

    model = HSGRAB(
        GRABConfig(
            hidden_dim=3,
            num_memories=2,
            num_steps=1,
            gate_init=1.0,
            anchor_mode="external",
        )
    )
    output, metrics = model(
        x,
        memory,
        anchor=x,
        memory_mask=torch.tensor([True, False]),
    )

    assert not bool(metrics["skipped_mark"][0, 0].item())
    assert bool(metrics["skipped_mix"][0, 0].item())
    assert torch.isfinite(output).all()
    assert torch.allclose(output[0, 0], target, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("eps", [1e-8, 1e-6, 1e-4])
def test_hs_grab_no_nans_across_eps_sweep(eps: float) -> None:
    """HS-GRAB should stay finite across a sweep of normalization eps values."""

    torch.manual_seed(31)
    x = _normalize_torch(torch.randn(3, 4, 5))
    memory = _normalize_torch(torch.randn(6, 5))

    model = HSGRAB(
        GRABConfig(
            hidden_dim=5,
            num_memories=6,
            num_steps=2,
            eps=eps,
            eps_dir=max(eps * 10.0, 1e-6),
            gate_init=0.6,
        )
    )
    output, metrics = model(x, memory)

    assert torch.isfinite(output).all()
    for value in metrics.values():
        assert torch.isfinite(value).all()


def test_hs_grab_handles_near_identical_hidden_and_retrieved_without_nans() -> None:
    """Near-identical hidden and retrieved directions should not produce NaNs."""

    x = _normalize_torch(torch.tensor([[[1.0, 1e-7, 0.0]]], dtype=torch.float32))
    memory = _normalize_torch(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32))

    model = HSGRAB(
        GRABConfig(
            hidden_dim=3,
            num_memories=2,
            num_steps=2,
            eps=1e-8,
            eps_dir=1e-5,
            gate_init=1.0,
        )
    )
    output, metrics = model(x, memory, memory_mask=torch.tensor([True, False]))

    assert torch.isfinite(output).all()
    assert torch.isfinite(metrics["output_norm"]).all()
    assert int(metrics["num_skipped_mark"].item()) >= 1


@pytest.mark.parametrize(
    ("anchor", "label"),
    [
        (torch.tensor([0.0, 1.0, 0.0]), "vector"),
        (
            torch.tensor(
                [
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ]
            ),
            "batch",
        ),
        (
            torch.tensor(
                [
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.70710677, 0.70710677, 0.0],
                ]
            ),
            "sequence",
        ),
        (
            torch.tensor(
                [
                    [
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [0.70710677, 0.70710677, 0.0],
                    ],
                    [
                        [0.0, 0.0, 1.0],
                        [0.70710677, 0.70710677, 0.0],
                        [0.0, 1.0, 0.0],
                    ],
                ]
            ),
            "full",
        ),
    ],
)
def test_hs_grab_supports_documented_anchor_broadcasts(anchor: torch.Tensor, label: str) -> None:
    """External anchors should broadcast according to the documented forms."""

    x = _normalize_torch(torch.ones(2, 3, 3) * torch.tensor([1.0, 0.0, 0.0]))
    memory = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    model = HSGRAB(
        GRABConfig(
            hidden_dim=3,
            num_memories=2,
            num_steps=1,
            gate_init=1.0,
            anchor_mode="external",
        )
    )
    output, _ = model(x, memory, anchor=anchor, memory_mask=torch.tensor([True, False]))

    batch_size, seq_len, hidden_dim = x.shape
    if anchor.ndim == 1:
        expected = anchor.view(1, 1, hidden_dim).expand(batch_size, seq_len, hidden_dim)
    elif anchor.ndim == 2 and anchor.shape[0] == batch_size:
        expected = anchor.unsqueeze(1).expand(batch_size, seq_len, hidden_dim)
    elif anchor.ndim == 2 and anchor.shape[0] == seq_len:
        expected = anchor.unsqueeze(0).expand(batch_size, seq_len, hidden_dim)
    else:
        expected = anchor
    expected = _normalize_torch(expected)

    assert torch.allclose(output, expected, atol=1e-5, rtol=1e-5), label


def test_batch_only_inputs_are_supported_for_torch_modules() -> None:
    """Batch-only HS, CS, and Hybrid inputs should be accepted as documented."""

    x = _normalize_torch(torch.tensor([[1.0, 0.2, 0.1], [0.8, 0.1, 0.4]], dtype=torch.float32))
    memory = _normalize_torch(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32))
    base_logits = torch.tensor([[0.2, 0.1], [0.15, -0.05]], dtype=torch.float32)
    mark_signal = torch.tensor([[0.6, -0.2], [0.5, -0.1]], dtype=torch.float32)

    config = GRABConfig(
        hidden_dim=3,
        num_memories=2,
        num_steps=1,
        gate_init=1.0,
        anchor_mode="external",
    )

    hs_model = HSGRAB(config)
    cs_model = CSGRAB(config)
    hybrid_model = HybridGRAB(config)

    hs_output, hs_metrics = hs_model(x, memory, anchor=torch.tensor([0.0, 1.0, 0.0]))
    cs_coeffs, cs_logits, _ = cs_model(base_logits, mark_signal)
    hybrid_output, hybrid_coeffs, hybrid_logits, _ = hybrid_model(
        x,
        memory,
        base_logits,
        mark_signal,
        anchor=torch.tensor([0.0, 1.0, 0.0]),
    )

    assert hs_output.shape == x.shape
    assert hs_metrics["output_norm"].shape == (x.shape[0],)
    assert cs_coeffs.shape == base_logits.shape
    assert cs_logits.shape == base_logits.shape
    assert hybrid_output.shape == x.shape
    assert hybrid_coeffs.shape == base_logits.shape
    assert hybrid_logits.shape == base_logits.shape


def test_hs_grab_rejects_invalid_anchor_shape_with_clear_error() -> None:
    """Unsupported anchor shapes should fail with a clear broadcast error."""

    x = _normalize_torch(torch.randn(2, 3, 4))
    memory = _normalize_torch(torch.randn(5, 4))
    model = HSGRAB(GRABConfig(hidden_dim=4, num_memories=5, anchor_mode="external"))

    with pytest.raises(ValueError, match="anchor shape .* broadcastable"):
        model(x, memory, anchor=torch.randn(2, 2, 2))


def test_cs_grab_returns_centered_logits_on_first_step_without_regularization() -> None:
    """With zero initial logits, the first CS step should equal the centered base update."""

    base_logits = torch.tensor([[0.9, 0.5, -0.1], [0.3, -0.2, 0.4]], dtype=torch.float32)
    mark_signal = torch.zeros_like(base_logits)

    model = CSGRAB(
        GRABConfig(
            hidden_dim=3,
            num_memories=3,
            num_steps=1,
            eta=0.0,
            lambda_base=1.0,
            tau=0.0,
            temperature=1.0,
        )
    )
    _, logits, _ = model(base_logits, mark_signal)

    expected = base_logits - base_logits.mean(dim=-1, keepdim=True)
    assert torch.allclose(logits, expected, atol=1e-6, rtol=1e-6)


def test_cs_grab_stays_finite_under_four_recurrent_steps() -> None:
    """Bounded CS-GRAB configurations should avoid NaNs and runaway logits."""

    torch.manual_seed(37)
    base_logits = torch.randn(2, 3, 5).clamp(-1.0, 1.0)
    mark_signal = torch.randn(2, 3, 5).clamp(-1.0, 1.0)

    model = CSGRAB(
        GRABConfig(
            hidden_dim=5,
            num_memories=5,
            num_steps=4,
            eta=0.7,
            lambda_base=0.8,
            tau=1.0,
            temperature=0.9,
            use_entropy_reg=True,
            entropy_reg_weight=0.25,
            use_load_balance_reg=True,
            load_balance_reg_weight=0.5,
            l2_reg_weight=0.1,
        )
    )
    coeffs, logits, metrics = model(base_logits, mark_signal)

    assert torch.isfinite(coeffs).all()
    assert torch.isfinite(logits).all()
    for value in metrics.values():
        assert torch.isfinite(value).all()
    assert logits.abs().max() < 25.0
