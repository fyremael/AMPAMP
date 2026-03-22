from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from .config import GRABConfig
from .metrics import GRABMetrics
from .retrieval import coefficient_entropy, masked_softmax, router_load, top_k_mass


class CSGRAB:
    """Coefficient-space GRAB module with recurrent centered logit updates."""

    def __init__(self, config: GRABConfig):
        self.config = config

    def __call__(
        self,
        base_logits: Array,
        mark_signal: Array,
        mask: Array | None = None,
    ) -> tuple[Array, Array, GRABMetrics]:
        """Run CS-GRAB and return ``(coeffs, logits, metrics)``."""

        base, squeeze_sequence = self._prepare_logits(base_logits, name="base_logits")
        mark, _ = self._prepare_logits(mark_signal, name="mark_signal")
        if base.shape != mark.shape:
            raise ValueError(
                f"base_logits shape {base.shape} must match mark_signal shape {mark.shape}."
            )

        token_mask = self._prepare_token_mask(mask, batch_size=base.shape[0], seq_len=base.shape[1])
        centered_base = self._center_logits(base)
        centered_mark = self._center_logits(mark)

        current_logits = jnp.zeros_like(base)
        step_metrics: list[GRABMetrics] = []
        coeffs = jnp.zeros_like(base)

        for _ in range(self.config.num_steps):
            regularizer_terms = self._regularizer_gradients(current_logits, token_mask)
            total_regularizer_grad = (
                regularizer_terms["entropy_grad"]
                + regularizer_terms["load_balance_grad"]
                + regularizer_terms["l2_grad"]
            )
            delta = (
                (self.config.eta * centered_mark)
                + (self.config.lambda_base * centered_base)
                - (self.config.tau * total_regularizer_grad)
            )

            next_logits = current_logits + delta
            next_logits = jnp.where(token_mask[..., None], next_logits, current_logits)
            coeffs = masked_softmax(
                next_logits / self.config.temperature,
                mask=token_mask[..., None],
                dim=-1,
                eps=self.config.eps,
            )
            coeff_entropy = coefficient_entropy(coeffs, eps=self.config.eps)
            mass = top_k_mass(coeffs, k=self.config.metrics_top_k)
            load = router_load(coeffs, token_mask=token_mask, eps=self.config.eps)

            step_metrics.append(
                {
                    "logits": next_logits,
                    "coeffs": coeffs,
                    "coeff_entropy": coeff_entropy,
                    "top_k_mass": mass,
                    "router_load": load,
                    "input_logit_norm": jnp.linalg.norm(current_logits, axis=-1),
                    "output_logit_norm": jnp.linalg.norm(next_logits, axis=-1),
                    "regularizer_grad_norm": jnp.linalg.norm(total_regularizer_grad, axis=-1),
                    "entropy_grad_norm": jnp.linalg.norm(regularizer_terms["entropy_grad"], axis=-1),
                    "load_balance_grad_norm": jnp.linalg.norm(regularizer_terms["load_balance_grad"], axis=-1),
                    "l2_grad_norm": jnp.linalg.norm(regularizer_terms["l2_grad"], axis=-1),
                }
            )
            current_logits = next_logits

        final_metrics = dict(step_metrics[-1])
        stacked_metrics = self._stack_step_metrics(step_metrics)
        final_metrics.update({f"step_{name}": value for name, value in stacked_metrics.items()})
        final_metrics["num_steps"] = jnp.asarray(self.config.num_steps, dtype=jnp.int32)
        final_metrics["temperature"] = jnp.asarray(self.config.temperature, dtype=base.dtype)

        if squeeze_sequence:
            coeffs = jnp.squeeze(coeffs, axis=1)
            current_logits = jnp.squeeze(current_logits, axis=1)
            final_metrics = self._squeeze_sequence_metrics(final_metrics)

        return coeffs, current_logits, final_metrics

    def _prepare_logits(self, logits: Array, name: str) -> tuple[Array, bool]:
        """Canonicalize logits to ``[B, L, K]``."""

        logits = jnp.asarray(logits)
        if logits.ndim == 2:
            logits = logits[:, None, :]
            squeeze_sequence = True
        elif logits.ndim == 3:
            squeeze_sequence = False
        else:
            raise ValueError(
                f"{name} must have shape [B, K] or [B, L, K]; received {logits.shape}."
            )
        if logits.shape[-1] != self.config.num_memories:
            raise ValueError(
                f"{name} final dimension {logits.shape[-1]} does not match config.num_memories {self.config.num_memories}."
            )
        return logits, squeeze_sequence

    def _prepare_token_mask(self, mask: Array | None, batch_size: int, seq_len: int) -> Array:
        """Broadcast token masks to ``[B, L]``."""

        if mask is None:
            return jnp.ones((batch_size, seq_len), dtype=bool)

        mask = jnp.asarray(mask, dtype=bool)
        if mask.ndim == 1:
            if mask.shape[0] != batch_size:
                raise ValueError("1D masks must have shape [B].")
            mask = mask[:, None]
        if mask.ndim != 2:
            raise ValueError("mask must have shape [B, L], [B, 1], [1, L], or [B].")
        try:
            broadcast_shape = jnp.broadcast_shapes(mask.shape, (batch_size, seq_len))
        except ValueError as exc:
            raise ValueError(
                f"mask shape {mask.shape} is not broadcastable to {(batch_size, seq_len)}."
            ) from exc
        if broadcast_shape != (batch_size, seq_len):
            raise ValueError(
                f"mask shape {mask.shape} is not broadcastable to {(batch_size, seq_len)}."
            )
        return jnp.broadcast_to(mask, (batch_size, seq_len))

    def _center_logits(self, logits: Array) -> Array:
        """Subtract the mean along the coefficient axis."""

        return logits - jnp.mean(logits, axis=-1, keepdims=True)

    def _softmax_jacobian_vector_product(self, coeffs: Array, vector: Array) -> Array:
        """Apply the softmax Jacobian to a vector without materializing it."""

        projection = jnp.sum(coeffs * vector, axis=-1, keepdims=True)
        return coeffs * (vector - projection)

    def _regularizer_gradients(self, logits: Array, token_mask: Array) -> dict[str, Array]:
        """Compute explicit logit-space gradients for supported regularizers."""

        coeffs = masked_softmax(logits, mask=token_mask[..., None], dim=-1, eps=self.config.eps)
        zero = jnp.zeros_like(logits)

        entropy_grad = zero
        if self.config.use_entropy_reg and self.config.entropy_reg_weight > 0.0:
            entropy_vector = -(jnp.log(jnp.clip(coeffs, min=self.config.eps)) + 1.0)
            entropy_grad = self.config.entropy_reg_weight * self._softmax_jacobian_vector_product(
                coeffs,
                entropy_vector,
            )

        load_balance_grad = zero
        if self.config.use_load_balance_reg and self.config.load_balance_reg_weight > 0.0:
            weights = token_mask.astype(logits.dtype)[..., None]
            denom = jnp.clip(jnp.sum(weights, axis=1, keepdims=True), min=1.0)
            load = jnp.sum(coeffs * weights, axis=1, keepdims=True) / denom
            uniform = jnp.full_like(load, 1.0 / logits.shape[-1])
            load_vector = self.config.load_balance_reg_weight * (weights / denom) * (load - uniform)
            load_balance_grad = self._softmax_jacobian_vector_product(coeffs, load_vector)

        l2_grad = zero
        if self.config.l2_reg_weight > 0.0:
            l2_grad = self.config.l2_reg_weight * logits

        return {
            "entropy_grad": entropy_grad,
            "load_balance_grad": load_balance_grad,
            "l2_grad": l2_grad,
        }

    def _stack_step_metrics(self, metrics: list[GRABMetrics]) -> GRABMetrics:
        """Stack same-shaped metrics across recurrent steps."""

        return {name: jnp.stack([step[name] for step in metrics], axis=0) for name in metrics[0]}

    def _squeeze_sequence_metrics(self, metrics: GRABMetrics) -> GRABMetrics:
        """Squeeze the singleton sequence axis for batch-only inputs."""

        squeezed: GRABMetrics = {}
        for name, value in metrics.items():
            if value.ndim >= 2 and value.shape[-1] == self.config.num_memories:
                if value.ndim >= 3 and value.shape[-2] == 1:
                    squeezed[name] = jnp.squeeze(value, axis=-2)
                else:
                    squeezed[name] = value
                continue
            if value.ndim >= 1 and value.shape[-1] == 1:
                squeezed[name] = jnp.squeeze(value, axis=-1)
                continue
            if value.ndim >= 3 and value.shape[1] == 1:
                squeezed[name] = jnp.squeeze(value, axis=1)
                continue
            if value.ndim >= 4 and value.shape[2] == 1:
                squeezed[name] = jnp.squeeze(value, axis=2)
                continue
            squeezed[name] = value
        return squeezed
