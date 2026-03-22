from __future__ import annotations

import math
from typing import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor

from .householder import l2_normalize
from .retrieval import coefficient_entropy, dot_product_scores, masked_softmax


def classification_probabilities_from_hidden(
    hidden: Tensor,
    memory: Tensor,
    *,
    beta: float,
    memory_mask: Tensor | None = None,
    eps: float = 1e-8,
) -> Tensor:
    """Project normalized hidden states onto normalized class memories and softmax them."""

    hidden = torch.as_tensor(hidden, dtype=torch.float32)
    memory = torch.as_tensor(memory, dtype=torch.float32, device=hidden.device)

    if hidden.ndim == 2:
        hidden = hidden.unsqueeze(1)
    elif hidden.ndim != 3:
        raise ValueError(
            "hidden must have shape [B, D] or [B, L, D] when computing classification "
            f"probabilities; received {tuple(hidden.shape)}."
        )

    if memory.ndim == 2:
        memory = memory.unsqueeze(0).expand(hidden.shape[0], -1, -1)
    elif memory.ndim != 3:
        raise ValueError(
            "memory must have shape [K, D] or [B, K, D] when computing classification "
            f"probabilities; received {tuple(memory.shape)}."
        )

    if memory.shape[0] != hidden.shape[0] or memory.shape[-1] != hidden.shape[-1]:
        raise ValueError(
            "hidden and memory must agree on batch size and hidden dim when computing "
            "classification probabilities; received "
            f"hidden {tuple(hidden.shape)} and memory {tuple(memory.shape)}."
        )

    score_mask = None
    if memory_mask is not None:
        memory_mask = torch.as_tensor(memory_mask, dtype=torch.bool, device=hidden.device)
        if memory_mask.ndim == 1:
            memory_mask = memory_mask.unsqueeze(0).expand(hidden.shape[0], -1)
        elif memory_mask.ndim != 2:
            raise ValueError(
                "memory_mask must have shape [K] or [B, K] when computing classification "
                f"probabilities; received {tuple(memory_mask.shape)}."
            )
        if memory_mask.shape[0] != hidden.shape[0] or memory_mask.shape[1] != memory.shape[1]:
            raise ValueError(
                "memory_mask must match the batch size and memory count used for classification "
                f"probabilities; received {tuple(memory_mask.shape)} for hidden {tuple(hidden.shape)} "
                f"and memory {tuple(memory.shape)}."
            )
        score_mask = memory_mask.unsqueeze(1)

    normalized_hidden = l2_normalize(hidden, eps=eps)
    normalized_memory = l2_normalize(memory, eps=eps)
    scores = dot_product_scores(normalized_hidden, normalized_memory, beta=beta)
    return masked_softmax(scores, mask=score_mask, dim=-1, eps=eps)


def summarize_classification_probabilities(
    probs: Tensor,
    labels: Tensor,
    *,
    mask: Tensor | None = None,
    eps: float = 1e-8,
    ece_bins: int = 10,
    selective_coverage: float = 0.8,
) -> dict[str, float]:
    """Summarize classification probabilities with loss, calibration, and confidence metrics."""

    if ece_bins <= 0:
        raise ValueError("ece_bins must be positive.")
    if not 0.0 < selective_coverage <= 1.0:
        raise ValueError("selective_coverage must lie in the interval (0, 1].")

    probs = torch.as_tensor(probs, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.long, device=probs.device)

    if probs.ndim == 2:
        probs = probs.unsqueeze(1)
    elif probs.ndim != 3:
        raise ValueError(
            "probs must have shape [B, K] or [B, L, K] when summarizing classification "
            f"probabilities; received {tuple(probs.shape)}."
        )

    if labels.ndim == 1:
        labels = labels.unsqueeze(1)
    elif labels.ndim != 2:
        raise ValueError(
            "labels must have shape [B] or [B, L] when summarizing classification probabilities; "
            f"received {tuple(labels.shape)}."
        )

    if labels.shape != probs.shape[:2]:
        raise ValueError(
            "labels must match the leading [B, L] dimensions of probs when summarizing "
            f"classification probabilities; received probs {tuple(probs.shape)} and labels {tuple(labels.shape)}."
        )

    if mask is None:
        valid_mask = torch.ones_like(labels, dtype=torch.bool, device=probs.device)
    else:
        valid_mask = torch.as_tensor(mask, dtype=torch.bool, device=probs.device)
        if valid_mask.ndim == 1:
            valid_mask = valid_mask.unsqueeze(1)
        elif valid_mask.ndim != 2:
            raise ValueError(
                "mask must have shape [B] or [B, L] when summarizing classification probabilities; "
                f"received {tuple(valid_mask.shape)}."
            )
        if valid_mask.shape != probs.shape[:2]:
            raise ValueError(
                "mask must match the leading [B, L] dimensions of probs when summarizing "
                f"classification probabilities; received probs {tuple(probs.shape)} and mask {tuple(valid_mask.shape)}."
            )

    flat_probs = probs[valid_mask]
    flat_labels = labels[valid_mask]
    if flat_probs.numel() == 0:
        return {
            "class_target_mass_mean": 0.0,
            "class_accuracy_mean": 0.0,
            "class_nll_mean": 0.0,
            "class_brier_mean": 0.0,
            "class_ece_mean": 0.0,
            "class_confidence_mean": 0.0,
            "class_entropy_mean": 0.0,
            "class_top1_margin_mean": 0.0,
            "class_selective_accuracy_at_80_coverage": 0.0,
            "class_selective_risk_at_80_coverage": 0.0,
        }

    safe_probs = flat_probs.clamp_min(eps)
    true_probs = safe_probs.gather(dim=-1, index=flat_labels.unsqueeze(-1)).squeeze(-1)
    predictions = safe_probs.argmax(dim=-1)
    correctness = predictions == flat_labels
    confidence = safe_probs.max(dim=-1).values

    if safe_probs.shape[-1] == 1:
        margin = confidence
    else:
        top_two = torch.topk(safe_probs, k=2, dim=-1).values
        margin = top_two[:, 0] - top_two[:, 1]

    one_hot = F.one_hot(flat_labels, num_classes=safe_probs.shape[-1]).to(dtype=safe_probs.dtype)
    selective_accuracy = _selective_accuracy(
        confidence=confidence,
        correctness=correctness.to(dtype=safe_probs.dtype),
        coverage=selective_coverage,
    )

    return {
        "class_target_mass_mean": float(true_probs.mean().item()),
        "class_accuracy_mean": float(correctness.to(dtype=safe_probs.dtype).mean().item()),
        "class_nll_mean": float((-true_probs.log()).mean().item()),
        "class_brier_mean": float(((safe_probs - one_hot) ** 2).sum(dim=-1).mean().item()),
        "class_ece_mean": float(_expected_calibration_error(confidence, correctness, bins=ece_bins).item()),
        "class_confidence_mean": float(confidence.mean().item()),
        "class_entropy_mean": float(coefficient_entropy(safe_probs, eps=eps).mean().item()),
        "class_top1_margin_mean": float(margin.mean().item()),
        "class_selective_accuracy_at_80_coverage": selective_accuracy,
        "class_selective_risk_at_80_coverage": float(1.0 - selective_accuracy),
    }


def summarize_hidden_classification(
    hidden: Tensor,
    memory: Tensor,
    labels: Tensor,
    *,
    beta: float,
    mask: Tensor | None = None,
    memory_mask: Tensor | None = None,
    eps: float = 1e-8,
    ece_bins: int = 10,
    selective_coverage: float = 0.8,
) -> dict[str, float]:
    """Summarize hidden states as class predictions against a prototype memory bank."""

    probs = classification_probabilities_from_hidden(
        hidden,
        memory,
        beta=beta,
        memory_mask=memory_mask,
        eps=eps,
    )
    return summarize_classification_probabilities(
        probs,
        labels,
        mask=mask,
        eps=eps,
        ece_bins=ece_bins,
        selective_coverage=selective_coverage,
    )


def _expected_calibration_error(
    confidence: Tensor,
    correctness: Tensor,
    *,
    bins: int,
) -> Tensor:
    """Compute a deterministic multiclass expected calibration error."""

    boundaries = torch.linspace(0.0, 1.0, steps=bins + 1, device=confidence.device, dtype=confidence.dtype)
    total = torch.zeros((), dtype=confidence.dtype, device=confidence.device)
    sample_count = max(int(confidence.numel()), 1)

    for index in range(bins):
        lower = boundaries[index]
        upper = boundaries[index + 1]
        if index == bins - 1:
            in_bin = (confidence >= lower) & (confidence <= upper)
        else:
            in_bin = (confidence >= lower) & (confidence < upper)
        if not bool(in_bin.any()):
            continue
        bin_weight = in_bin.to(dtype=confidence.dtype).sum() / sample_count
        bin_confidence = confidence[in_bin].mean()
        bin_accuracy = correctness[in_bin].to(dtype=confidence.dtype).mean()
        total = total + (bin_confidence - bin_accuracy).abs() * bin_weight
    return total


def _selective_accuracy(
    *,
    confidence: Tensor,
    correctness: Tensor,
    coverage: float,
) -> float:
    """Compute accuracy on the most-confident examples up to the requested coverage."""

    if confidence.numel() == 0:
        return 0.0
    keep_count = max(1, int(math.ceil(float(confidence.numel()) * coverage)))
    ranked = torch.argsort(confidence, descending=True)
    selected = correctness[ranked[:keep_count]]
    return float(selected.mean().item())


__all__ = [
    "classification_probabilities_from_hidden",
    "summarize_classification_probabilities",
    "summarize_hidden_classification",
]
