from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .householder import l2_normalize


@dataclass(frozen=True)
class RetrievalResult:
    """Outputs from a retrieval step over a memory bank."""

    scores: Tensor
    coeffs: Tensor
    retrieved: Tensor
    entropy: Tensor
    top_k_mass: Tensor
    router_load: Tensor
    retrieval_norm: Tensor


def masked_softmax(
    logits: Tensor,
    mask: Tensor | None,
    dim: int = -1,
    eps: float = 1e-8,
) -> Tensor:
    """Apply a numerically stable masked softmax."""

    if mask is None:
        return torch.softmax(logits, dim=dim)

    mask = mask.to(dtype=torch.bool, device=logits.device)
    try:
        broadcast_shape = torch.broadcast_shapes(logits.shape, mask.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"Mask shape {mask.shape} is not broadcastable to logits shape {logits.shape}."
        ) from exc

    logits = torch.broadcast_to(logits, broadcast_shape)
    mask = torch.broadcast_to(mask, broadcast_shape)

    masked_logits = torch.where(mask, logits, torch.full_like(logits, torch.finfo(logits.dtype).min))
    has_valid = mask.any(dim=dim, keepdim=True)
    max_logits = torch.where(
        has_valid,
        masked_logits.amax(dim=dim, keepdim=True),
        torch.zeros_like(masked_logits.amax(dim=dim, keepdim=True)),
    )
    exp_logits = torch.exp(masked_logits - max_logits) * mask.to(dtype=logits.dtype)
    normalizer = exp_logits.sum(dim=dim, keepdim=True).clamp_min(eps)
    probs = exp_logits / normalizer
    return torch.where(has_valid, probs, torch.zeros_like(probs))


def topk_masked_softmax(
    logits: Tensor,
    mask: Tensor | None,
    top_k: int | None,
    dim: int = -1,
    eps: float = 1e-8,
) -> Tensor:
    """Apply masked softmax after restricting to the top-k logits."""

    if top_k is None or top_k >= logits.shape[dim]:
        return masked_softmax(logits, mask=mask, dim=dim, eps=eps)

    if top_k <= 0:
        raise ValueError("top_k must be positive when provided.")

    if mask is None:
        combined_mask = torch.ones_like(logits, dtype=torch.bool)
        masked_logits = logits
    else:
        combined_mask = torch.broadcast_to(mask.to(dtype=torch.bool, device=logits.device), logits.shape)
        masked_logits = torch.where(
            combined_mask,
            logits,
            torch.full_like(logits, torch.finfo(logits.dtype).min),
        )

    top_k = min(top_k, logits.shape[dim])
    top_indices = torch.topk(masked_logits, k=top_k, dim=dim).indices
    keep_mask = torch.zeros_like(logits, dtype=torch.bool).scatter(dim, top_indices, True)
    combined_mask = combined_mask & keep_mask
    return masked_softmax(logits, mask=combined_mask, dim=dim, eps=eps)


def coefficient_entropy(coeffs: Tensor, eps: float = 1e-8) -> Tensor:
    """Compute coefficient entropy along the final axis."""

    safe_coeffs = coeffs.clamp_min(eps)
    return -(coeffs * safe_coeffs.log()).sum(dim=-1)


def top_k_mass(coeffs: Tensor, k: int) -> Tensor:
    """Compute the mass assigned to the largest-k coefficients."""

    if k <= 0:
        raise ValueError("k must be positive.")
    k = min(k, coeffs.shape[-1])
    return torch.topk(coeffs, k=k, dim=-1).values.sum(dim=-1)


def router_load(coeffs: Tensor, token_mask: Tensor | None, eps: float = 1e-8) -> Tensor:
    """Average retrieval coefficients across valid sequence positions."""

    if token_mask is None:
        weights = torch.ones_like(coeffs[..., :1])
    else:
        weights = token_mask.to(dtype=coeffs.dtype, device=coeffs.device).unsqueeze(-1)

    total_weight = weights.sum(dim=1).clamp_min(eps)
    return (coeffs * weights).sum(dim=1) / total_weight


def dot_product_scores(
    hidden: Tensor,
    memory: Tensor,
    beta: float,
    bias: Tensor | None = None,
) -> Tensor:
    """Compute beta-scaled dot-product retrieval scores."""

    scores = beta * torch.einsum("bld,bkd->blk", hidden, memory)
    if bias is not None:
        scores = scores + bias
    return scores


def bilinear_scores(
    hidden: Tensor,
    memory: Tensor,
    weight: Tensor,
    beta: float,
    bias: Tensor | None = None,
) -> Tensor:
    """Compute beta-scaled bilinear retrieval scores."""

    projected_hidden = torch.matmul(hidden, weight)
    return dot_product_scores(projected_hidden, memory, beta=beta, bias=bias)


def mlp_scores(
    hidden: Tensor,
    memory: Tensor,
    scorer,
    beta: float,
    bias: Tensor | None = None,
) -> Tensor:
    """Compute beta-scaled MLP retrieval scores."""

    hidden_pair = hidden.unsqueeze(2).expand(-1, -1, memory.shape[1], -1)
    memory_pair = memory.unsqueeze(1).expand(-1, hidden.shape[1], -1, -1)
    scores = beta * scorer(torch.cat([hidden_pair, memory_pair], dim=-1)).squeeze(-1)
    if bias is not None:
        scores = scores + bias
    return scores


def retrieve_direction(
    scores: Tensor,
    memory: Tensor,
    token_mask: Tensor | None,
    memory_mask: Tensor | None,
    top_k: int | None,
    metrics_top_k: int,
    eps: float,
    fallback: Tensor | None = None,
) -> RetrievalResult:
    """Convert scores into coefficients and a normalized retrieved direction."""

    if scores.ndim != 3:
        raise ValueError("scores must have shape [B, L, K].")
    if memory.ndim != 3:
        raise ValueError("memory must have shape [B, K, D].")
    if scores.shape[0] != memory.shape[0] or scores.shape[-1] != memory.shape[1]:
        raise ValueError("scores and memory must agree on batch size and memory count.")

    coeff_mask = None
    if memory_mask is not None:
        coeff_mask = memory_mask.to(dtype=torch.bool, device=scores.device).unsqueeze(1)

    coeffs = topk_masked_softmax(scores, mask=coeff_mask, top_k=top_k, dim=-1, eps=eps)
    if token_mask is not None:
        coeffs = coeffs * token_mask.to(dtype=coeffs.dtype, device=coeffs.device).unsqueeze(-1)

    weighted_memory = torch.einsum("blk,bkd->bld", coeffs, memory)
    retrieved = l2_normalize(weighted_memory, eps=eps)
    retrieval_norm = torch.linalg.vector_norm(weighted_memory, dim=-1)
    if fallback is not None:
        use_fallback = retrieval_norm < eps
        if token_mask is not None:
            use_fallback = use_fallback | ~token_mask.to(dtype=torch.bool, device=scores.device)
        retrieved = torch.where(use_fallback.unsqueeze(-1), fallback, retrieved)

    return RetrievalResult(
        scores=scores,
        coeffs=coeffs,
        retrieved=retrieved,
        entropy=coefficient_entropy(coeffs, eps=eps),
        top_k_mass=top_k_mass(coeffs, k=metrics_top_k),
        router_load=router_load(coeffs, token_mask=token_mask, eps=eps),
        retrieval_norm=retrieval_norm,
    )


__all__ = [
    "RetrievalResult",
    "bilinear_scores",
    "coefficient_entropy",
    "dot_product_scores",
    "masked_softmax",
    "mlp_scores",
    "retrieve_direction",
    "router_load",
    "top_k_mass",
    "topk_masked_softmax",
]
