from __future__ import annotations

from dataclasses import dataclass

import jax.nn as jnn
import jax.numpy as jnp
from jax import Array

from .householder import l2_normalize


@dataclass(frozen=True)
class RetrievalResult:
    """Outputs from a retrieval step over a memory bank."""

    scores: Array
    coeffs: Array
    retrieved: Array
    entropy: Array
    top_k_mass: Array
    router_load: Array
    retrieval_norm: Array


def masked_softmax(
    logits: Array,
    mask: Array | None,
    dim: int = -1,
    eps: float = 1e-8,
) -> Array:
    """Apply a numerically stable masked softmax."""

    if mask is None:
        return jnn.softmax(logits, axis=dim)

    mask = jnp.asarray(mask, dtype=bool)
    try:
        broadcast_shape = jnp.broadcast_shapes(logits.shape, mask.shape)
    except ValueError as exc:
        raise ValueError(
            f"Mask shape {mask.shape} is not broadcastable to logits shape {logits.shape}."
        ) from exc

    logits = jnp.broadcast_to(logits, broadcast_shape)
    mask = jnp.broadcast_to(mask, broadcast_shape)

    masked_logits = jnp.where(mask, logits, jnp.full_like(logits, jnp.finfo(logits.dtype).min))
    has_valid = jnp.any(mask, axis=dim, keepdims=True)
    max_logits = jnp.where(
        has_valid,
        jnp.max(masked_logits, axis=dim, keepdims=True),
        jnp.zeros_like(jnp.max(masked_logits, axis=dim, keepdims=True)),
    )
    exp_logits = jnp.exp(masked_logits - max_logits) * mask.astype(logits.dtype)
    normalizer = jnp.clip(jnp.sum(exp_logits, axis=dim, keepdims=True), min=eps)
    probs = exp_logits / normalizer
    return jnp.where(has_valid, probs, jnp.zeros_like(probs))


def topk_masked_softmax(
    logits: Array,
    mask: Array | None,
    top_k: int | None,
    dim: int = -1,
    eps: float = 1e-8,
) -> Array:
    """Apply masked softmax after restricting to the top-k logits."""

    if dim != -1:
        raise ValueError("topk_masked_softmax currently supports only the final axis.")
    if top_k is None or top_k >= logits.shape[-1]:
        return masked_softmax(logits, mask=mask, dim=dim, eps=eps)
    if top_k <= 0:
        raise ValueError("top_k must be positive when provided.")

    if mask is None:
        combined_mask = jnp.ones_like(logits, dtype=bool)
        masked_logits = logits
    else:
        combined_mask = jnp.broadcast_to(jnp.asarray(mask, dtype=bool), logits.shape)
        masked_logits = jnp.where(
            combined_mask,
            logits,
            jnp.full_like(logits, jnp.finfo(logits.dtype).min),
        )

    top_k = min(top_k, logits.shape[-1])
    top_indices = jnp.argsort(masked_logits, axis=-1)[..., -top_k:]
    keep_mask = jnp.any(
        jnn.one_hot(top_indices, logits.shape[-1], dtype=bool),
        axis=-2,
    )
    combined_mask = combined_mask & keep_mask
    return masked_softmax(logits, mask=combined_mask, dim=-1, eps=eps)


def coefficient_entropy(coeffs: Array, eps: float = 1e-8) -> Array:
    """Compute coefficient entropy along the final axis."""

    safe_coeffs = jnp.clip(coeffs, min=eps)
    return -(coeffs * jnp.log(safe_coeffs)).sum(axis=-1)


def top_k_mass(coeffs: Array, k: int) -> Array:
    """Compute the mass assigned to the largest-k coefficients."""

    if k <= 0:
        raise ValueError("k must be positive.")
    k = min(k, coeffs.shape[-1])
    return jnp.sum(jnp.sort(coeffs, axis=-1)[..., -k:], axis=-1)


def router_load(coeffs: Array, token_mask: Array | None, eps: float = 1e-8) -> Array:
    """Average retrieval coefficients across valid sequence positions."""

    if token_mask is None:
        weights = jnp.ones_like(coeffs[..., :1])
    else:
        weights = jnp.asarray(token_mask, dtype=coeffs.dtype)[..., None]

    total_weight = jnp.clip(jnp.sum(weights, axis=1), min=eps)
    return jnp.sum(coeffs * weights, axis=1) / total_weight


def dot_product_scores(
    hidden: Array,
    memory: Array,
    beta: float,
    bias: Array | None = None,
) -> Array:
    """Compute beta-scaled dot-product retrieval scores."""

    scores = beta * jnp.einsum("bld,bkd->blk", hidden, memory)
    if bias is not None:
        scores = scores + bias
    return scores


def bilinear_scores(
    hidden: Array,
    memory: Array,
    weight: Array,
    beta: float,
    bias: Array | None = None,
) -> Array:
    """Compute beta-scaled bilinear retrieval scores."""

    projected_hidden = jnp.matmul(hidden, weight)
    return dot_product_scores(projected_hidden, memory, beta=beta, bias=bias)


def mlp_scores(
    hidden: Array,
    memory: Array,
    scorer_params: dict[str, Array],
    beta: float,
    bias: Array | None = None,
) -> Array:
    """Compute beta-scaled MLP retrieval scores."""

    hidden_pair = jnp.broadcast_to(hidden[:, :, None, :], (hidden.shape[0], hidden.shape[1], memory.shape[1], hidden.shape[2]))
    memory_pair = jnp.broadcast_to(memory[:, None, :, :], (memory.shape[0], hidden.shape[1], memory.shape[1], memory.shape[2]))
    pair = jnp.concatenate([hidden_pair, memory_pair], axis=-1)
    hidden_activations = jnp.tanh(jnp.einsum("...d,df->...f", pair, scorer_params["w1"]) + scorer_params["b1"])
    scores = beta * (jnp.einsum("...f,fo->...o", hidden_activations, scorer_params["w2"]) + scorer_params["b2"]).squeeze(-1)
    if bias is not None:
        scores = scores + bias
    return scores


def retrieve_direction(
    scores: Array,
    memory: Array,
    token_mask: Array | None,
    memory_mask: Array | None,
    top_k: int | None,
    metrics_top_k: int,
    eps: float,
    fallback: Array | None = None,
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
        coeff_mask = jnp.asarray(memory_mask, dtype=bool)[:, None, :]

    coeffs = topk_masked_softmax(scores, mask=coeff_mask, top_k=top_k, dim=-1, eps=eps)
    if token_mask is not None:
        coeffs = coeffs * jnp.asarray(token_mask, dtype=coeffs.dtype)[..., None]

    weighted_memory = jnp.einsum("blk,bkd->bld", coeffs, memory)
    retrieved = l2_normalize(weighted_memory, eps=eps)
    retrieval_norm = jnp.linalg.norm(weighted_memory, axis=-1)
    if fallback is not None:
        use_fallback = retrieval_norm < eps
        if token_mask is not None:
            use_fallback = use_fallback | ~jnp.asarray(token_mask, dtype=bool)
        retrieved = jnp.where(use_fallback[..., None], fallback, retrieved)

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
