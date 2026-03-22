from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


def _validate_vector_input(name: str, x: Tensor) -> None:
    """Validate that a tensor contains vectors on its last axis."""

    if x.ndim == 0:
        raise ValueError(f"{name} must have at least one dimension.")


def _validate_pairwise_shapes(x: Tensor, direction: Tensor, name: str) -> None:
    """Ensure a direction tensor is compatible with an input tensor."""

    _validate_vector_input("x", x)
    _validate_vector_input(name, direction)
    if x.shape[-1] != direction.shape[-1]:
        raise ValueError(
            f"{name} last dimension must match x: {direction.shape[-1]} != {x.shape[-1]}."
        )
    try:
        torch.broadcast_shapes(x.shape[:-1], direction.shape[:-1])
    except RuntimeError as exc:
        raise ValueError(
            f"{name} leading dimensions {direction.shape[:-1]} are not broadcastable "
            f"with x leading dimensions {x.shape[:-1]}."
        ) from exc


@dataclass(frozen=True)
class HouseholderOps:
    """Torch Householder utilities shared by GRAB modules."""

    eps: float = 1e-8
    eps_dir: float = 1e-6

    def l2_normalize(self, x: Tensor) -> Tensor:
        """Normalize vectors along the last dimension with epsilon flooring."""

        _validate_vector_input("x", x)
        denom = torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(self.eps)
        return x / denom

    def apply_householder(self, x: Tensor, u: Tensor | None) -> Tensor:
        """Apply ``H(u)x`` without materializing dense reflection matrices."""

        _validate_vector_input("x", x)
        if u is None:
            return x
        _validate_pairwise_shapes(x, u, "u")
        u_unit = self.l2_normalize(u)
        return self._apply_householder_unit(x, u_unit)

    def apply_two_reflections(
        self,
        x: Tensor,
        u: Tensor | None,
        v: Tensor | None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Apply ``H(v)H(u)x`` with explicit degenerate-direction skipping."""

        _validate_vector_input("x", x)

        u_unit, skipped_u = self._coerce_direction(x, u, "u")
        v_unit, skipped_v = self._coerce_direction(x, v, "v")

        first = self._apply_householder_unit(x, u_unit)
        output = self._apply_householder_unit(first, v_unit)

        metrics = {
            "input_norm": torch.linalg.vector_norm(x, dim=-1),
            "intermediate_norm": torch.linalg.vector_norm(first, dim=-1),
            "output_norm": torch.linalg.vector_norm(output, dim=-1),
            "skipped_u": skipped_u,
            "skipped_v": skipped_v,
            "num_skipped_u": skipped_u.to(dtype=torch.int32).sum(),
            "num_skipped_v": skipped_v.to(dtype=torch.int32).sum(),
        }
        return output, metrics

    def _apply_householder_unit(self, x: Tensor, u_unit: Tensor | None) -> Tensor:
        """Apply a Householder reflection for unit or zero directions."""

        if u_unit is None:
            return x
        projection = torch.sum(u_unit * x, dim=-1, keepdim=True)
        return x - (2.0 * u_unit * projection)

    def _coerce_direction(
        self,
        x: Tensor,
        direction: Tensor | None,
        name: str,
    ) -> tuple[Tensor | None, Tensor]:
        """Normalize a direction tensor and zero out degenerate entries."""

        if direction is None:
            skipped = torch.ones(x.shape[:-1], dtype=torch.bool, device=x.device)
            return None, skipped

        _validate_pairwise_shapes(x, direction, name)
        batch_shape = torch.broadcast_shapes(x.shape[:-1], direction.shape[:-1])
        norm = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        is_valid = norm >= self.eps_dir
        safe_direction = torch.where(
            is_valid,
            direction / norm.clamp_min(self.eps),
            torch.zeros_like(direction),
        )
        skipped = torch.broadcast_to(~is_valid.squeeze(-1), batch_shape)
        return safe_direction, skipped


def l2_normalize(x: Tensor, eps: float = 1e-8) -> Tensor:
    """Normalize vectors along the last dimension with configurable epsilon."""

    return HouseholderOps(eps=eps).l2_normalize(x)


def apply_householder(
    x: Tensor,
    u: Tensor | None,
    eps: float = 1e-8,
) -> Tensor:
    """Apply a vectorized Householder reflection without dense matrices."""

    return HouseholderOps(eps=eps).apply_householder(x, u)


def apply_two_reflections(
    x: Tensor,
    u: Tensor | None,
    v: Tensor | None,
    eps: float = 1e-8,
    eps_dir: float = 1e-6,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Apply two Householder reflections with skip-on-degenerate semantics."""

    return HouseholderOps(eps=eps, eps_dir=eps_dir).apply_two_reflections(x, u, v)


__all__ = [
    "HouseholderOps",
    "apply_householder",
    "apply_two_reflections",
    "l2_normalize",
]
