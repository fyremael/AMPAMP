from __future__ import annotations

import numpy as np
import pytest


def _explicit_householder(x: np.ndarray, direction: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Apply a single Householder reflection in NumPy for test expectations."""

    denom = max(float(np.linalg.norm(direction)), eps)
    unit = direction / denom
    return x - (2.0 * unit * np.dot(unit, x))


BACKENDS: dict[str, dict[str, object]] = {}

try:
    import jax.numpy as jnp

    from grab_jax.householder import apply_householder as jax_apply_householder
    from grab_jax.householder import apply_two_reflections as jax_apply_two_reflections

    BACKENDS["jax"] = {
        "apply_householder": jax_apply_householder,
        "apply_two_reflections": jax_apply_two_reflections,
        "array": lambda x: jnp.asarray(x, dtype=jnp.float32),
        "to_numpy": np.asarray,
    }
except ImportError:
    pass

try:
    import torch

    from grab_torch.householder import apply_householder as torch_apply_householder
    from grab_torch.householder import apply_two_reflections as torch_apply_two_reflections

    BACKENDS["torch"] = {
        "apply_householder": torch_apply_householder,
        "apply_two_reflections": torch_apply_two_reflections,
        "array": lambda x: torch.tensor(x, dtype=torch.float32),
        "to_numpy": lambda x: x.detach().cpu().numpy(),
    }
except ImportError:
    pass

if not BACKENDS:
    pytest.skip("requires torch or jax", allow_module_level=True)


def _backend(name: str) -> dict[str, object]:
    """Look up backend-specific adapters for a test run."""

    return BACKENDS[name]


@pytest.mark.parametrize("backend_name", sorted(BACKENDS))
def test_householder_preserves_norms(backend_name: str) -> None:
    """A single Householder reflection should preserve vector norms."""

    backend = _backend(backend_name)
    rng = np.random.default_rng(7)
    x = rng.normal(size=(4, 3, 8)).astype(np.float32)
    u = rng.normal(size=(4, 1, 8)).astype(np.float32)

    y = backend["apply_householder"](backend["array"](x), backend["array"](u))
    np.testing.assert_allclose(
        np.linalg.norm(backend["to_numpy"](y), axis=-1),
        np.linalg.norm(x, axis=-1),
        atol=1e-5,
        rtol=1e-5,
    )


@pytest.mark.parametrize("backend_name", sorted(BACKENDS))
def test_householder_is_an_involution(backend_name: str) -> None:
    """Applying the same reflection twice should recover the input."""

    backend = _backend(backend_name)
    rng = np.random.default_rng(11)
    x = rng.normal(size=(2, 5, 6)).astype(np.float32)
    u = rng.normal(size=(1, 5, 6)).astype(np.float32)

    first = backend["apply_householder"](backend["array"](x), backend["array"](u))
    second = backend["apply_householder"](first, backend["array"](u))
    np.testing.assert_allclose(
        backend["to_numpy"](second),
        x,
        atol=1e-5,
        rtol=1e-5,
    )


@pytest.mark.parametrize("backend_name", sorted(BACKENDS))
def test_two_reflections_skip_degenerate_directions(backend_name: str) -> None:
    """Near-zero directions should be skipped instead of reflected."""

    backend = _backend(backend_name)
    rng = np.random.default_rng(19)
    x = rng.normal(size=(2, 3, 5)).astype(np.float32)
    u = np.full((2, 1, 5), 1e-10, dtype=np.float32)
    v = rng.normal(size=(2, 1, 5)).astype(np.float32)

    y, metrics = backend["apply_two_reflections"](
        backend["array"](x),
        backend["array"](u),
        backend["array"](v),
        eps_dir=1e-6,
    )
    expected = backend["apply_householder"](backend["array"](x), backend["array"](v))

    np.testing.assert_allclose(
        backend["to_numpy"](y),
        backend["to_numpy"](expected),
        atol=1e-5,
        rtol=1e-5,
    )
    skipped_u = backend["to_numpy"](metrics["skipped_u"])
    skipped_v = backend["to_numpy"](metrics["skipped_v"])
    assert skipped_u.shape == (2, 3)
    assert skipped_u.all()
    assert not skipped_v.any()
    assert int(np.asarray(backend["to_numpy"](metrics["num_skipped_u"]))) == 6
    assert int(np.asarray(backend["to_numpy"](metrics["num_skipped_v"]))) == 0


@pytest.mark.parametrize("backend_name", sorted(BACKENDS))
def test_two_reflections_support_broadcasted_vectorized_batches(backend_name: str) -> None:
    """Broadcasted directions should match an explicit batched loop."""

    backend = _backend(backend_name)
    rng = np.random.default_rng(23)
    x = rng.normal(size=(2, 3, 4)).astype(np.float32)
    u = rng.normal(size=(2, 1, 4)).astype(np.float32)
    v = rng.normal(size=(1, 3, 4)).astype(np.float32)

    y, metrics = backend["apply_two_reflections"](
        backend["array"](x),
        backend["array"](u),
        backend["array"](v),
    )

    expected = np.empty_like(x)
    for batch_index in range(x.shape[0]):
        for token_index in range(x.shape[1]):
            reflected = _explicit_householder(x[batch_index, token_index], u[batch_index, 0])
            expected[batch_index, token_index] = _explicit_householder(
                reflected,
                v[0, token_index],
            )

    np.testing.assert_allclose(
        backend["to_numpy"](y),
        expected,
        atol=1e-5,
        rtol=1e-5,
    )
    assert not backend["to_numpy"](metrics["skipped_u"]).any()
    assert not backend["to_numpy"](metrics["skipped_v"]).any()
