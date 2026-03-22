from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array


def _validate_vector_input(name: str, x: Array) -> None:
    """Validate that an array contains vectors on its last axis."""

    if x.ndim == 0:
        raise ValueError(f"{name} must have at least one dimension.")


def _validate_pairwise_shapes(x: Array, direction: Array, name: str) -> None:
    """Ensure a direction array is compatible with an input array."""

    _validate_vector_input("x", x)
    _validate_vector_input(name, direction)
    if x.shape[-1] != direction.shape[-1]:
        raise ValueError(
            f"{name} last dimension must match x: {direction.shape[-1]} != {x.shape[-1]}."
        )
    try:
        jnp.broadcast_shapes(x.shape[:-1], direction.shape[:-1])
    except ValueError as exc:
        raise ValueError(
            f"{name} leading dimensions {direction.shape[:-1]} are not broadcastable "
            f"with x leading dimensions {x.shape[:-1]}."
        ) from exc


@dataclass(frozen=True)
class HouseholderOps:
    """JAX Householder utilities shared by GRAB modules."""

    eps: float = 1e-8
    eps_dir: float = 1e-6

    def l2_normalize(self, x: Array) -> Array:
        """Normalize vectors along the last dimension with epsilon flooring."""

        _validate_vector_input("x", x)
        denom = jnp.linalg.norm(x, axis=-1, keepdims=True)
        return x / jnp.clip(denom, min=self.eps)

    def apply_householder(self, x: Array, u: Array | None) -> Array:
        """Apply ``H(u)x`` without materializing dense reflection matrices."""

        _validate_vector_input("x", x)
        if u is None:
            return x
        _validate_pairwise_shapes(x, u, "u")
        u_unit = self.l2_normalize(u)
        return self._apply_householder_unit(x, u_unit)

    def apply_two_reflections(
        self,
        x: Array,
        u: Array | None,
        v: Array | None,
    ) -> tuple[Array, dict[str, Array]]:
        """Apply ``H(v)H(u)x`` with explicit degenerate-direction skipping."""

        _validate_vector_input("x", x)

        u_unit, skipped_u = self._coerce_direction(x, u, "u")
        v_unit, skipped_v = self._coerce_direction(x, v, "v")

        first = self._apply_householder_unit(x, u_unit)
        output = self._apply_householder_unit(first, v_unit)

        metrics = {
            "input_norm": jnp.linalg.norm(x, axis=-1),
            "intermediate_norm": jnp.linalg.norm(first, axis=-1),
            "output_norm": jnp.linalg.norm(output, axis=-1),
            "skipped_u": skipped_u,
            "skipped_v": skipped_v,
            "num_skipped_u": jnp.sum(skipped_u.astype(jnp.int32)),
            "num_skipped_v": jnp.sum(skipped_v.astype(jnp.int32)),
        }
        return output, metrics

    def _apply_householder_unit(self, x: Array, u_unit: Array | None) -> Array:
        """Apply a Householder reflection for unit or zero directions."""

        if u_unit is None:
            return x
        projection = jnp.sum(u_unit * x, axis=-1, keepdims=True)
        return x - (2.0 * u_unit * projection)

    def _coerce_direction(
        self,
        x: Array,
        direction: Array | None,
        name: str,
    ) -> tuple[Array | None, Array]:
        """Normalize a direction array and zero out degenerate entries."""

        if direction is None:
            skipped = jnp.ones(x.shape[:-1], dtype=bool)
            return None, skipped

        _validate_pairwise_shapes(x, direction, name)
        batch_shape = jnp.broadcast_shapes(x.shape[:-1], direction.shape[:-1])
        norm = jnp.linalg.norm(direction, axis=-1, keepdims=True)
        is_valid = norm >= self.eps_dir
        safe_direction = jnp.where(
            is_valid,
            direction / jnp.clip(norm, min=self.eps),
            jnp.zeros_like(direction),
        )
        skipped = jnp.broadcast_to(jnp.logical_not(jnp.squeeze(is_valid, axis=-1)), batch_shape)
        return safe_direction, skipped


def l2_normalize(x: Array, eps: float = 1e-8) -> Array:
    """Normalize vectors along the last dimension with configurable epsilon."""

    return HouseholderOps(eps=eps).l2_normalize(x)


def apply_householder(
    x: Array,
    u: Array | None,
    eps: float = 1e-8,
) -> Array:
    """Apply a vectorized Householder reflection without dense matrices."""

    return HouseholderOps(eps=eps).apply_householder(x, u)


def apply_two_reflections(
    x: Array,
    u: Array | None,
    v: Array | None,
    eps: float = 1e-8,
    eps_dir: float = 1e-6,
) -> tuple[Array, dict[str, Array]]:
    """Apply two Householder reflections with skip-on-degenerate semantics."""

    return HouseholderOps(eps=eps, eps_dir=eps_dir).apply_two_reflections(x, u, v)


__all__ = [
    "HouseholderOps",
    "apply_householder",
    "apply_two_reflections",
    "l2_normalize",
]
