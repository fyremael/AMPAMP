from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
from torch import Tensor, nn

from .config import GRABConfig
from .cs_grab import CSGRAB
from .householder import l2_normalize
from .hs_grab import HSGRAB
from .hybrid import HybridGRAB
from .metrics import GRABMetrics


class MultiHeadHybridGRAB(nn.Module):
    """Experimental multi-head composition that averages several HybridGRAB heads."""

    def __init__(
        self,
        config: GRABConfig,
        *,
        num_heads: int = 2,
        parameter_jitter_std: float = 0.0,
        jitter_seed: int = 0,
    ) -> None:
        super().__init__()
        if num_heads <= 0:
            raise ValueError("num_heads must be positive.")
        if parameter_jitter_std < 0.0:
            raise ValueError("parameter_jitter_std must be non-negative.")

        self.config = config
        self.num_heads = num_heads
        self.parameter_jitter_std = parameter_jitter_std

        generator = torch.Generator().manual_seed(jitter_seed)
        heads: list[HybridGRAB] = []
        for _ in range(num_heads):
            head = HybridGRAB(config)
            if parameter_jitter_std > 0.0:
                self._jitter_head_parameters(head, std=parameter_jitter_std, generator=generator)
            heads.append(head)
        self.heads = nn.ModuleList(heads)

    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        base_logits: Tensor,
        mark_signal: Tensor,
        anchor: Tensor | None = None,
        mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, GRABMetrics]:
        """Run multiple HybridGRAB heads and average their outputs."""

        hidden_outputs: list[Tensor] = []
        coeff_outputs: list[Tensor] = []
        logit_outputs: list[Tensor] = []
        head_metrics: list[GRABMetrics] = []

        for head in self.heads:
            hidden, coeffs, logits, metrics = head(
                x,
                memory,
                base_logits,
                mark_signal,
                anchor=anchor,
                mask=mask,
                memory_mask=memory_mask,
            )
            hidden_outputs.append(hidden)
            coeff_outputs.append(coeffs)
            logit_outputs.append(logits)
            head_metrics.append(metrics)

        hidden_stack = torch.stack(hidden_outputs, dim=0)
        coeff_stack = torch.stack(coeff_outputs, dim=0)
        logit_stack = torch.stack(logit_outputs, dim=0)

        combined_hidden = l2_normalize(hidden_stack.mean(dim=0), eps=self.config.eps)
        combined_coeffs = coeff_stack.mean(dim=0)
        combined_logits = logit_stack.mean(dim=0)

        metrics: GRABMetrics = {
            "head_hidden_stack": hidden_stack,
            "head_coeff_stack": coeff_stack,
            "head_logit_stack": logit_stack,
            "head_diversity": self._head_diversity(hidden_stack),
            "num_heads": torch.tensor(self.num_heads, dtype=torch.int32, device=combined_hidden.device),
        }
        for index, head_metric in enumerate(head_metrics):
            for name, value in head_metric.items():
                metrics[f"head_{index}_{name}"] = value
        return combined_hidden, combined_coeffs, combined_logits, metrics

    @staticmethod
    def _jitter_head_parameters(
        head: nn.Module,
        *,
        std: float,
        generator: torch.Generator,
    ) -> None:
        """Apply small deterministic Gaussian jitter to a head's learnable parameters."""

        with torch.no_grad():
            for parameter in head.parameters():
                noise = torch.randn(
                    parameter.shape,
                    dtype=parameter.dtype,
                    device=parameter.device,
                    generator=generator,
                )
                parameter.add_(std * noise)

    def _head_diversity(self, hidden_stack: Tensor) -> Tensor:
        """Measure average pairwise cosine disagreement across heads."""

        if self.num_heads == 1:
            return torch.zeros_like(hidden_stack[0, ..., 0])

        normalized = l2_normalize(hidden_stack, eps=self.config.eps)
        pairwise_distances: list[Tensor] = []
        for left in range(self.num_heads):
            for right in range(left + 1, self.num_heads):
                cosine = (normalized[left] * normalized[right]).sum(dim=-1)
                pairwise_distances.append(1.0 - cosine)
        return torch.stack(pairwise_distances, dim=0).mean(dim=0)


class ReScoredHybridGRAB(nn.Module):
    """Experimental Hybrid variant that re-scores the memory bank at every inner step."""

    def __init__(self, config: GRABConfig, *, rescore_weight: float = 1.0) -> None:
        super().__init__()
        if rescore_weight < 0.0:
            raise ValueError("rescore_weight must be non-negative.")

        self.config = config
        self.rescore_weight = float(rescore_weight)
        self.step_config = replace(config, num_steps=1)
        self.step_cs = CSGRAB(self.step_config)
        self.step_hs = HSGRAB(self.step_config)

    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        base_logits: Tensor,
        mark_signal: Tensor,
        anchor: Tensor | None = None,
        mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, GRABMetrics]:
        """Run iterative re-scoring Hybrid updates and return the final step outputs."""

        hidden, squeeze_sequence = self.step_hs._prepare_hidden(x)
        token_mask = self.step_hs._prepare_token_mask(
            mask,
            batch_size=hidden.shape[0],
            seq_len=hidden.shape[1],
            device=hidden.device,
        )
        memory_bank = self.step_hs._prepare_memory(
            memory,
            batch_size=hidden.shape[0],
            device=hidden.device,
            dtype=hidden.dtype,
        )
        prepared_memory_mask = self.step_hs._prepare_memory_mask(
            memory_mask,
            batch_size=hidden.shape[0],
            num_memories=memory_bank.shape[1],
            device=hidden.device,
        )

        prepared_base = self._prepare_step_logits(
            base_logits,
            name="base_logits",
            batch_size=hidden.shape[0],
            seq_len=hidden.shape[1],
            device=hidden.device,
        )
        prepared_mark = self._prepare_step_logits(
            mark_signal,
            name="mark_signal",
            batch_size=hidden.shape[0],
            seq_len=hidden.shape[1],
            device=hidden.device,
        )

        step_metrics: list[GRABMetrics] = []
        current_hidden = hidden
        final_coeffs = torch.zeros_like(prepared_base)
        final_logits = torch.zeros_like(prepared_base)

        for _ in range(self.config.num_steps):
            scores = self.step_hs._score_memories(current_hidden, memory_bank)
            rescored_base = prepared_base + (self.rescore_weight * scores)
            coeffs, logits, cs_metrics = self.step_cs(rescored_base, prepared_mark, mask=token_mask)
            coeffs_for_retrieval = coeffs.unsqueeze(1) if coeffs.ndim == 2 else coeffs

            masked_coeffs = coeffs_for_retrieval * prepared_memory_mask.unsqueeze(1).to(coeffs_for_retrieval.dtype)
            coeff_sums = masked_coeffs.sum(dim=-1, keepdim=True)
            normalized_coeffs = torch.where(
                coeff_sums > 0.0,
                masked_coeffs / coeff_sums.clamp_min(self.config.eps),
                torch.zeros_like(masked_coeffs),
            )
            weighted_memory = torch.einsum("blk,bkd->bld", normalized_coeffs, memory_bank)
            retrieval_norm = torch.linalg.vector_norm(weighted_memory, dim=-1)
            retrieved = self.step_hs.ops.l2_normalize(weighted_memory)
            retrieved = torch.where(
                ((retrieval_norm < self.config.eps) | ~token_mask).unsqueeze(-1),
                current_hidden,
                retrieved,
            )

            next_hidden, hs_metrics = self.step_hs.forward_from_retrieval(
                x=current_hidden,
                retrieved=retrieved,
                anchor=anchor,
                mask=token_mask,
            )
            if next_hidden.ndim == 2:
                next_hidden = next_hidden.unsqueeze(1)

            combined_step_metrics: GRABMetrics = {
                "rescore_scores": scores,
                "rescore_coeffs": normalized_coeffs,
                "rescore_retrieval_norm": retrieval_norm,
            }
            for name, value in cs_metrics.items():
                combined_step_metrics[f"cs_{name}"] = value
            for name, value in hs_metrics.items():
                combined_step_metrics[f"hs_{name}"] = value

            step_metrics.append(combined_step_metrics)
            current_hidden = next_hidden
            final_coeffs = coeffs_for_retrieval
            final_logits = logits.unsqueeze(1) if logits.ndim == 2 else logits

        final_metrics = dict(step_metrics[-1])
        final_metrics.update({f"step_{name}": torch.stack([step[name] for step in step_metrics], dim=0) for name in step_metrics[0]})
        final_metrics["num_steps"] = torch.tensor(self.config.num_steps, dtype=torch.int32, device=hidden.device)
        final_metrics["rescore_weight"] = torch.tensor(self.rescore_weight, dtype=hidden.dtype, device=hidden.device)

        if squeeze_sequence:
            current_hidden = current_hidden.squeeze(1)
            final_coeffs = final_coeffs.squeeze(1)
            final_logits = final_logits.squeeze(1)
            final_metrics = self._squeeze_sequence_metrics(final_metrics)

        return current_hidden, final_coeffs, final_logits, final_metrics

    def _prepare_step_logits(
        self,
        logits: Tensor,
        *,
        name: str,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> Tensor:
        """Prepare logits for iterative re-scoring by matching the hidden sequence layout."""

        prepared, _ = self.step_cs._prepare_logits(logits.to(device=device), name=name)
        if prepared.shape[0] != batch_size:
            raise ValueError(
                f"{name} batch dimension {prepared.shape[0]} does not match hidden batch size {batch_size}."
            )
        if prepared.shape[1] == seq_len:
            return prepared
        if prepared.shape[1] == 1:
            return prepared.expand(-1, seq_len, -1)
        raise ValueError(
            f"{name} sequence dimension {prepared.shape[1]} must match hidden sequence length {seq_len} or be 1."
        )

    def _squeeze_sequence_metrics(self, metrics: GRABMetrics) -> GRABMetrics:
        """Squeeze the singleton sequence axis for batch-only inputs."""

        squeezed: GRABMetrics = {}
        for name, value in metrics.items():
            if value.ndim >= 4 and value.shape[2] == 1:
                squeezed[name] = value.squeeze(2)
                continue
            if value.ndim >= 3 and value.shape[1] == 1:
                squeezed[name] = value.squeeze(1)
                continue
            squeezed[name] = value
        return squeezed


def adapt_memory_bank(
    memory: Tensor,
    hidden: Tensor,
    coeffs: Tensor,
    *,
    token_mask: Tensor | None = None,
    momentum: float = 0.9,
    eps: float = 1e-8,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Functionally adapt a memory bank toward coefficient-weighted hidden states."""

    if not 0.0 <= momentum <= 1.0:
        raise ValueError("momentum must lie in [0, 1].")
    if eps <= 0.0:
        raise ValueError("eps must be positive.")

    hidden_prepared, coeffs_prepared, mask_prepared = _prepare_memory_adaptation_inputs(
        hidden=hidden,
        coeffs=coeffs,
        token_mask=token_mask,
    )

    normalized_memory = l2_normalize(memory, eps=eps)
    weights = coeffs_prepared * mask_prepared.unsqueeze(-1).to(dtype=coeffs_prepared.dtype, device=coeffs_prepared.device)

    if normalized_memory.ndim == 2:
        if normalized_memory.shape[0] != coeffs_prepared.shape[-1]:
            raise ValueError(
                f"memory has {normalized_memory.shape[0]} entries but coeffs target {coeffs_prepared.shape[-1]}."
            )
        numerator = torch.einsum("blk,bld->kd", weights, hidden_prepared)
        denominator = weights.sum(dim=(0, 1))
        proposed = torch.where(
            denominator.unsqueeze(-1) > 0.0,
            numerator / denominator.unsqueeze(-1).clamp_min(eps),
            normalized_memory,
        )
        proposed = l2_normalize(proposed, eps=eps)
        updated = torch.where(
            denominator.unsqueeze(-1) > 0.0,
            l2_normalize((momentum * normalized_memory) + ((1.0 - momentum) * proposed), eps=eps),
            normalized_memory,
        )
        shift = (updated * normalized_memory).sum(dim=-1)
        metrics = {
            "updated_entries": (denominator > 0.0).to(dtype=torch.int32).sum(),
            "mean_assignment_mass": denominator.mean(),
            "memory_cosine_shift": shift,
        }
        return updated, metrics

    if normalized_memory.ndim != 3 or normalized_memory.shape[0] != hidden_prepared.shape[0]:
        raise ValueError(
            "memory must have shape [K, D] or [B, K, D] matching the hidden batch size."
        )
    if normalized_memory.shape[1] != coeffs_prepared.shape[-1]:
        raise ValueError(
            f"memory has {normalized_memory.shape[1]} entries but coeffs target {coeffs_prepared.shape[-1]}."
        )

    numerator = torch.einsum("blk,bld->bkd", weights, hidden_prepared)
    denominator = weights.sum(dim=1)
    proposed = torch.where(
        denominator.unsqueeze(-1) > 0.0,
        numerator / denominator.unsqueeze(-1).clamp_min(eps),
        normalized_memory,
    )
    proposed = l2_normalize(proposed, eps=eps)
    updated = torch.where(
        denominator.unsqueeze(-1) > 0.0,
        l2_normalize((momentum * normalized_memory) + ((1.0 - momentum) * proposed), eps=eps),
        normalized_memory,
    )
    shift = (updated * normalized_memory).sum(dim=-1)
    metrics = {
        "updated_entries": (denominator > 0.0).to(dtype=torch.int32).sum(),
        "mean_assignment_mass": denominator.mean(),
        "memory_cosine_shift": shift,
    }
    return updated, metrics


def _prepare_memory_adaptation_inputs(
    *,
    hidden: Tensor,
    coeffs: Tensor,
    token_mask: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Canonicalize hidden states, coefficients, and token masks for memory adaptation."""

    if hidden.ndim == 2:
        hidden_prepared = hidden.unsqueeze(1)
    elif hidden.ndim == 3:
        hidden_prepared = hidden
    else:
        raise ValueError(f"hidden must have shape [B, D] or [B, L, D]; received {tuple(hidden.shape)}.")

    if coeffs.ndim == 2:
        coeffs_prepared = coeffs.unsqueeze(1)
    elif coeffs.ndim == 3:
        coeffs_prepared = coeffs
    else:
        raise ValueError(f"coeffs must have shape [B, K] or [B, L, K]; received {tuple(coeffs.shape)}.")

    if hidden_prepared.shape[:2] != coeffs_prepared.shape[:2]:
        raise ValueError(
            f"hidden shape {tuple(hidden_prepared.shape)} and coeffs shape {tuple(coeffs_prepared.shape)} must agree on [B, L]."
        )

    hidden_prepared = l2_normalize(hidden_prepared)
    if token_mask is None:
        mask_prepared = torch.ones(
            hidden_prepared.shape[0],
            hidden_prepared.shape[1],
            dtype=torch.bool,
            device=hidden_prepared.device,
        )
    else:
        mask_prepared = token_mask.to(dtype=torch.bool, device=hidden_prepared.device)
        if mask_prepared.ndim == 1:
            if mask_prepared.shape[0] != hidden_prepared.shape[0]:
                raise ValueError("1D token_mask must have shape [B].")
            mask_prepared = mask_prepared.unsqueeze(1)
        if mask_prepared.ndim != 2:
            raise ValueError("token_mask must have shape [B], [B, L], [B, 1], or [1, L].")
        try:
            broadcast_shape = torch.broadcast_shapes(mask_prepared.shape, hidden_prepared.shape[:2])
        except RuntimeError as exc:
            raise ValueError(
                f"token_mask shape {tuple(mask_prepared.shape)} is not broadcastable to {tuple(hidden_prepared.shape[:2])}."
            ) from exc
        if broadcast_shape != hidden_prepared.shape[:2]:
            raise ValueError(
                f"token_mask shape {tuple(mask_prepared.shape)} is not broadcastable to {tuple(hidden_prepared.shape[:2])}."
            )
        mask_prepared = torch.broadcast_to(mask_prepared, hidden_prepared.shape[:2])

    return hidden_prepared, coeffs_prepared.to(dtype=hidden_prepared.dtype), mask_prepared


__all__ = [
    "MultiHeadHybridGRAB",
    "ReScoredHybridGRAB",
    "adapt_memory_bank",
]
