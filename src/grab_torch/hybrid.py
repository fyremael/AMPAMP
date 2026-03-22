from __future__ import annotations

import torch
from torch import Tensor, nn

from .config import GRABConfig
from .cs_grab import CSGRAB
from .hs_grab import HSGRAB
from .metrics import GRABMetrics


class HybridGRAB(nn.Module):
    """CS-GRAB coefficient sharpening followed by HS-GRAB state updates."""

    def __init__(self, config: GRABConfig):
        super().__init__()
        self.config = config
        self.cs_grab = CSGRAB(config)
        self.hs_grab = HSGRAB(config)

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
        """Run HybridGRAB and return ``(hidden, coeffs, logits, metrics)``."""

        hidden, squeeze_sequence = self.hs_grab._prepare_hidden(x)
        token_mask = self.hs_grab._prepare_token_mask(
            mask,
            batch_size=hidden.shape[0],
            seq_len=hidden.shape[1],
            device=hidden.device,
        )
        memory_bank = self.hs_grab._prepare_memory(
            memory,
            batch_size=hidden.shape[0],
            device=hidden.device,
            dtype=hidden.dtype,
        )
        prepared_memory_mask = self.hs_grab._prepare_memory_mask(
            memory_mask,
            batch_size=hidden.shape[0],
            num_memories=memory_bank.shape[1],
            device=hidden.device,
        )

        coeffs, logits, cs_metrics = self.cs_grab(base_logits, mark_signal, mask=mask)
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
        retrieved = self.hs_grab.ops.l2_normalize(weighted_memory)
        retrieved = torch.where(
            ((retrieval_norm < self.config.eps) | ~token_mask).unsqueeze(-1),
            hidden,
            retrieved,
        )

        hidden_output, hs_metrics = self.hs_grab.forward_from_retrieval(
            x=x,
            retrieved=retrieved,
            anchor=anchor,
            mask=mask,
        )

        hybrid_metrics = self._merge_metrics(
            cs_metrics=cs_metrics,
            hs_metrics=hs_metrics,
            hybrid_coeffs=normalized_coeffs,
            retrieval_norm=retrieval_norm,
            squeeze_sequence=squeeze_sequence,
        )
        return hidden_output, coeffs, logits, hybrid_metrics

    def _merge_metrics(
        self,
        cs_metrics: GRABMetrics,
        hs_metrics: GRABMetrics,
        hybrid_coeffs: Tensor,
        retrieval_norm: Tensor,
        squeeze_sequence: bool,
    ) -> GRABMetrics:
        """Merge CS and HS metrics with stable prefixes."""

        merged: GRABMetrics = {}
        for name, value in cs_metrics.items():
            merged[f"cs_{name}"] = value
        for name, value in hs_metrics.items():
            merged[f"hs_{name}"] = value

        if squeeze_sequence:
            hybrid_coeffs = hybrid_coeffs.squeeze(1)
            retrieval_norm = retrieval_norm.squeeze(1)
        merged["hybrid_coeffs"] = hybrid_coeffs
        merged["hybrid_retrieval_norm"] = retrieval_norm
        return merged
