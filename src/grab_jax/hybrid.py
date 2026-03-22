from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from .config import GRABConfig
from .cs_grab import CSGRAB
from .hs_grab import HSGRAB
from .metrics import GRABMetrics


class HybridGRAB:
    """CS-GRAB coefficient sharpening followed by HS-GRAB state updates."""

    def __init__(
        self,
        config: GRABConfig,
        *,
        hs_grab: HSGRAB | None = None,
        cs_grab: CSGRAB | None = None,
    ) -> None:
        self.config = config
        self.cs_grab = cs_grab or CSGRAB(config)
        self.hs_grab = hs_grab or HSGRAB(config)

    def __call__(
        self,
        x: Array,
        memory: Array,
        base_logits: Array,
        mark_signal: Array,
        anchor: Array | None = None,
        mask: Array | None = None,
        memory_mask: Array | None = None,
    ) -> tuple[Array, Array, Array, GRABMetrics]:
        """Run HybridGRAB and return ``(hidden, coeffs, logits, metrics)``."""

        hidden, squeeze_sequence = self.hs_grab._prepare_hidden(x)
        token_mask = self.hs_grab._prepare_token_mask(mask, batch_size=hidden.shape[0], seq_len=hidden.shape[1])
        memory_bank = self.hs_grab._prepare_memory(memory, batch_size=hidden.shape[0], dtype=hidden.dtype)
        prepared_memory_mask = self.hs_grab._prepare_memory_mask(
            memory_mask,
            batch_size=hidden.shape[0],
            num_memories=memory_bank.shape[1],
        )

        coeffs, logits, cs_metrics = self.cs_grab(base_logits, mark_signal, mask=mask)
        coeffs_for_retrieval = coeffs[:, None, :] if coeffs.ndim == 2 else coeffs

        masked_coeffs = coeffs_for_retrieval * prepared_memory_mask[:, None, :].astype(coeffs_for_retrieval.dtype)
        coeff_sums = jnp.sum(masked_coeffs, axis=-1, keepdims=True)
        normalized_coeffs = jnp.where(
            coeff_sums > 0.0,
            masked_coeffs / jnp.clip(coeff_sums, min=self.config.eps),
            jnp.zeros_like(masked_coeffs),
        )
        weighted_memory = jnp.einsum("blk,bkd->bld", normalized_coeffs, memory_bank)
        retrieval_norm = jnp.linalg.norm(weighted_memory, axis=-1)
        retrieved = self.hs_grab.ops.l2_normalize(weighted_memory)
        retrieved = jnp.where(
            ((retrieval_norm < self.config.eps) | ~token_mask)[..., None],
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
        hybrid_coeffs: Array,
        retrieval_norm: Array,
        squeeze_sequence: bool,
    ) -> GRABMetrics:
        """Merge CS and HS metrics with stable prefixes."""

        merged: GRABMetrics = {}
        for name, value in cs_metrics.items():
            merged[f"cs_{name}"] = value
        for name, value in hs_metrics.items():
            merged[f"hs_{name}"] = value

        if squeeze_sequence:
            hybrid_coeffs = jnp.squeeze(hybrid_coeffs, axis=1)
            retrieval_norm = jnp.squeeze(retrieval_norm, axis=1)
        merged["hybrid_coeffs"] = hybrid_coeffs
        merged["hybrid_retrieval_norm"] = retrieval_norm
        return merged
