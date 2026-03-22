from __future__ import annotations

import math

import jax.nn as jnn
import jax.numpy as jnp
from jax import Array

from .config import GRABConfig
from .householder import HouseholderOps
from .metrics import GRABMetrics
from .retrieval import bilinear_scores, dot_product_scores, mlp_scores, retrieve_direction


class HSGRAB:
    """Hyperspherical GRAB module operating on normalized hidden states."""

    def __init__(
        self,
        config: GRABConfig,
        *,
        learned_anchor: Array | None = None,
        bilinear_weight: Array | None = None,
        scorer_params: dict[str, Array] | None = None,
        gate_parameter: Array | None = None,
    ) -> None:
        self.config = config
        self.ops = HouseholderOps(eps=config.eps, eps_dir=config.eps_dir)
        self.learned_anchor = learned_anchor
        if config.anchor_mode == "learned" and self.learned_anchor is None:
            self.learned_anchor = jnp.concatenate(
                [jnp.ones((1,), dtype=jnp.float32), jnp.zeros((config.hidden_dim - 1,), dtype=jnp.float32)]
            )

        self.bilinear_weight = bilinear_weight
        if config.scorer == "bilinear" and self.bilinear_weight is None:
            self.bilinear_weight = jnp.eye(config.hidden_dim, dtype=jnp.float32)

        self.scorer_params = scorer_params
        self.gate_parameter = gate_parameter
        if config.use_gated_residual and config.learnable_gate and self.gate_parameter is None:
            self.gate_parameter = jnp.asarray(self._probability_to_logit(config.gate_init), dtype=jnp.float32)

    def __call__(
        self,
        x: Array,
        memory: Array,
        anchor: Array | None = None,
        mask: Array | None = None,
        memory_mask: Array | None = None,
    ) -> tuple[Array, GRABMetrics]:
        """Run recurrent HS-GRAB updates and return ``(hidden, metrics)``."""

        hidden, squeeze_sequence = self._prepare_hidden(x)
        token_mask = self._prepare_token_mask(mask, batch_size=hidden.shape[0], seq_len=hidden.shape[1])
        memory_bank = self._prepare_memory(memory, batch_size=hidden.shape[0], dtype=hidden.dtype)
        prepared_memory_mask = self._prepare_memory_mask(
            memory_mask,
            batch_size=hidden.shape[0],
            num_memories=memory_bank.shape[1],
        )
        prepared_anchor = None
        if anchor is not None:
            prepared_anchor = self._prepare_anchor_tensor(anchor, target_shape=hidden.shape, dtype=hidden.dtype)

        step_metrics: list[GRABMetrics] = []
        current_hidden = hidden
        for _ in range(self.config.num_steps):
            current_hidden, metrics = self._run_single_step(
                hidden=current_hidden,
                memory=memory_bank,
                anchor=prepared_anchor,
                token_mask=token_mask,
                memory_mask=prepared_memory_mask,
            )
            step_metrics.append(metrics)

        stacked_metrics = self._stack_step_metrics(step_metrics)
        final_metrics = dict(step_metrics[-1])
        final_metrics.update({f"step_{name}": value for name, value in stacked_metrics.items()})
        final_metrics["num_steps"] = jnp.asarray(self.config.num_steps, dtype=jnp.int32)

        if squeeze_sequence:
            current_hidden = jnp.squeeze(current_hidden, axis=1)
            final_metrics = self._squeeze_sequence_metrics(final_metrics)
        return current_hidden, final_metrics

    def forward_from_retrieval(
        self,
        x: Array,
        retrieved: Array,
        anchor: Array | None = None,
        mask: Array | None = None,
    ) -> tuple[Array, GRABMetrics]:
        """Run HS-GRAB from a prepared retrieved direction and return ``(hidden, metrics)``."""

        hidden, squeeze_sequence = self._prepare_hidden(x)
        token_mask = self._prepare_token_mask(mask, batch_size=hidden.shape[0], seq_len=hidden.shape[1])
        prepared_anchor = None
        if anchor is not None:
            prepared_anchor = self._prepare_anchor_tensor(anchor, target_shape=hidden.shape, dtype=hidden.dtype)
        prepared_retrieved = self._prepare_retrieved_tensor(retrieved, hidden=hidden, token_mask=token_mask)

        step_metrics: list[GRABMetrics] = []
        current_hidden = hidden
        for _ in range(self.config.num_steps):
            current_hidden, metrics = self._run_single_step_from_retrieved(
                hidden=current_hidden,
                retrieved=prepared_retrieved,
                anchor=prepared_anchor,
                token_mask=token_mask,
            )
            step_metrics.append(metrics)

        stacked_metrics = self._stack_step_metrics(step_metrics)
        final_metrics = dict(step_metrics[-1])
        final_metrics.update({f"step_{name}": value for name, value in stacked_metrics.items()})
        final_metrics["num_steps"] = jnp.asarray(self.config.num_steps, dtype=jnp.int32)

        if squeeze_sequence:
            current_hidden = jnp.squeeze(current_hidden, axis=1)
            final_metrics = self._squeeze_sequence_metrics(final_metrics)
        return current_hidden, final_metrics

    def _run_single_step(
        self,
        hidden: Array,
        memory: Array,
        anchor: Array | None,
        token_mask: Array,
        memory_mask: Array,
    ) -> tuple[Array, GRABMetrics]:
        """Run a single HS-GRAB step and collect step-local metrics."""

        resolved_anchor = self._resolve_anchor(hidden, anchor=anchor, token_mask=token_mask)
        scores = self._score_memories(hidden, memory)
        retrieval = retrieve_direction(
            scores=scores,
            memory=memory,
            token_mask=token_mask,
            memory_mask=memory_mask,
            top_k=self.config.top_k,
            metrics_top_k=self.config.metrics_top_k,
            eps=self.config.eps,
            fallback=hidden,
        )
        next_hidden, metrics = self._run_single_step_from_retrieved(
            hidden=hidden,
            retrieved=retrieval.retrieved,
            anchor=resolved_anchor,
            token_mask=token_mask,
        )
        metrics.update(
            {
                "scores": retrieval.scores,
                "coeffs": retrieval.coeffs,
                "coeff_entropy": retrieval.entropy,
                "top_k_mass": retrieval.top_k_mass,
                "router_load": retrieval.router_load,
                "retrieval_norm": retrieval.retrieval_norm,
            }
        )
        return next_hidden, metrics

    def _run_single_step_from_retrieved(
        self,
        hidden: Array,
        retrieved: Array,
        anchor: Array | None,
        token_mask: Array,
    ) -> tuple[Array, GRABMetrics]:
        """Run a single HS-GRAB step given a prepared retrieved direction."""

        resolved_anchor = self._resolve_anchor(hidden, anchor=anchor, token_mask=token_mask)
        resolved_anchor = jnp.where(token_mask[..., None], resolved_anchor, hidden)

        reflected, reflection_metrics = self.ops.apply_two_reflections(
            hidden,
            hidden - retrieved,
            hidden - resolved_anchor,
        )

        alpha = self._gate_alpha(hidden)
        alpha_tensor = jnp.full(hidden.shape[:-1], float(alpha), dtype=hidden.dtype)
        mixed_hidden = reflected
        if self.config.use_gated_residual:
            mixed_hidden = ((1.0 - alpha) * hidden) + (alpha * reflected)
        next_hidden = self.ops.l2_normalize(mixed_hidden)
        next_hidden = jnp.where(token_mask[..., None], next_hidden, hidden)

        input_cosine = self._cosine_similarity(hidden, retrieved)
        output_cosine = self._cosine_similarity(next_hidden, retrieved)
        skipped_mark = reflection_metrics["skipped_u"] & token_mask
        skipped_mix = reflection_metrics["skipped_v"] & token_mask

        metrics: GRABMetrics = {
            "retrieved": retrieved,
            "anchor": resolved_anchor,
            "input_norm": jnp.linalg.norm(hidden, axis=-1),
            "output_norm": jnp.linalg.norm(next_hidden, axis=-1),
            "retrieval_cosine": input_cosine,
            "cosine_delta": output_cosine - input_cosine,
            "gate_alpha": alpha_tensor,
            "skipped_mark": skipped_mark,
            "skipped_mix": skipped_mix,
            "num_skipped_mark": jnp.sum(skipped_mark.astype(jnp.int32)),
            "num_skipped_mix": jnp.sum(skipped_mix.astype(jnp.int32)),
            "retrieval_norm": jnp.linalg.norm(retrieved, axis=-1),
        }
        return next_hidden, metrics

    def _prepare_hidden(self, x: Array) -> tuple[Array, bool]:
        """Canonicalize hidden input to ``[B, L, D]`` and normalize it."""

        x = jnp.asarray(x)
        if x.ndim == 2:
            x = x[:, None, :]
            squeeze_sequence = True
        elif x.ndim == 3:
            squeeze_sequence = False
        else:
            raise ValueError(f"x must have shape [B, D] or [B, L, D]; received {x.shape}.")
        if x.shape[-1] != self.config.hidden_dim:
            raise ValueError(
                f"x hidden dimension {x.shape[-1]} does not match config.hidden_dim {self.config.hidden_dim}."
            )
        return self.ops.l2_normalize(x), squeeze_sequence

    def _prepare_memory(self, memory: Array, batch_size: int, dtype: jnp.dtype) -> Array:
        """Canonicalize memory input to ``[B, K, D]`` and normalize it."""

        memory = jnp.asarray(memory, dtype=dtype)
        if memory.ndim == 2:
            memory_bank = jnp.broadcast_to(memory[None, :, :], (batch_size, memory.shape[0], memory.shape[1]))
        elif memory.ndim == 3 and memory.shape[0] == batch_size:
            memory_bank = memory
        else:
            raise ValueError(
                "memory must have shape [K, D] or [B, K, D]; "
                f"received {memory.shape} for batch size {batch_size}."
            )
        if memory_bank.shape[-1] != self.config.hidden_dim:
            raise ValueError(
                f"memory hidden dimension {memory_bank.shape[-1]} does not match config.hidden_dim {self.config.hidden_dim}."
            )
        if memory_bank.shape[1] != self.config.num_memories:
            raise ValueError(
                f"memory contains {memory_bank.shape[1]} entries but config.num_memories is {self.config.num_memories}."
            )
        return self.ops.l2_normalize(memory_bank)

    def _prepare_token_mask(self, mask: Array | None, batch_size: int, seq_len: int) -> Array:
        """Broadcast token masks to ``[B, L]``."""

        if mask is None:
            return jnp.ones((batch_size, seq_len), dtype=bool)

        mask = jnp.asarray(mask, dtype=bool)
        if mask.ndim == 1:
            if mask.shape[0] != batch_size:
                raise ValueError("1D token masks must have shape [B].")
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

    def _prepare_memory_mask(self, memory_mask: Array | None, batch_size: int, num_memories: int) -> Array:
        """Broadcast memory masks to ``[B, K]``."""

        if memory_mask is None:
            return jnp.ones((batch_size, num_memories), dtype=bool)

        memory_mask = jnp.asarray(memory_mask, dtype=bool)
        if memory_mask.ndim == 1:
            if memory_mask.shape[0] != num_memories:
                raise ValueError("1D memory masks must have shape [K].")
            memory_mask = memory_mask[None, :]
        if memory_mask.ndim != 2:
            raise ValueError("memory_mask must have shape [K], [B, K], or [1, K].")
        try:
            broadcast_shape = jnp.broadcast_shapes(memory_mask.shape, (batch_size, num_memories))
        except ValueError as exc:
            raise ValueError(
                f"memory_mask shape {memory_mask.shape} is not broadcastable to {(batch_size, num_memories)}."
            ) from exc
        if broadcast_shape != (batch_size, num_memories):
            raise ValueError(
                f"memory_mask shape {memory_mask.shape} is not broadcastable to {(batch_size, num_memories)}."
            )
        return jnp.broadcast_to(memory_mask, (batch_size, num_memories))

    def _prepare_anchor_tensor(self, anchor: Array, target_shape: tuple[int, int, int], dtype: jnp.dtype) -> Array:
        """Broadcast external anchors to match the hidden shape."""

        batch_size, seq_len, hidden_dim = target_shape
        anchor = jnp.asarray(anchor, dtype=dtype)

        if anchor.ndim == 1:
            if anchor.shape[0] != hidden_dim:
                raise ValueError("1D anchors must have shape [D].")
            anchor = anchor.reshape(1, 1, hidden_dim)
        elif anchor.ndim == 2:
            if anchor.shape[-1] != hidden_dim:
                raise ValueError("2D anchors must have shape [B, D] or [L, D].")
            if anchor.shape[0] == batch_size:
                anchor = anchor[:, None, :]
            elif anchor.shape[0] == seq_len:
                anchor = anchor[None, :, :]
            elif anchor.shape[0] == 1:
                anchor = anchor[:, None, :]
            else:
                raise ValueError(
                    "2D anchors must match the batch size or sequence length in their first dimension."
                )
        elif anchor.ndim != 3:
            raise ValueError(
                "anchor must have shape [D], [B, D], [L, D], or [B, L, D]; "
                f"received {anchor.shape}."
            )

        try:
            broadcast_shape = jnp.broadcast_shapes(anchor.shape, target_shape)
        except ValueError as exc:
            raise ValueError(
                f"anchor shape {anchor.shape} is not broadcastable to {target_shape}."
            ) from exc
        if broadcast_shape != target_shape:
            raise ValueError(
                f"anchor shape {anchor.shape} is not broadcastable to {target_shape}."
            )
        return self.ops.l2_normalize(jnp.broadcast_to(anchor, target_shape))

    def _prepare_retrieved_tensor(self, retrieved: Array, hidden: Array, token_mask: Array) -> Array:
        """Broadcast and normalize retrieved directions to match the hidden shape."""

        prepared = self._prepare_anchor_tensor(retrieved, target_shape=hidden.shape, dtype=hidden.dtype)
        retrieved_norm = jnp.linalg.norm(prepared, axis=-1)
        use_hidden = (retrieved_norm < self.config.eps) | ~token_mask
        return jnp.where(use_hidden[..., None], hidden, prepared)

    def _resolve_anchor(self, hidden: Array, anchor: Array | None, token_mask: Array) -> Array:
        """Resolve the anchor according to the configured anchor mode."""

        if anchor is not None:
            return anchor

        if self.config.anchor_mode == "sequence_mean":
            weights = token_mask.astype(hidden.dtype)[..., None]
            denom = jnp.sum(weights, axis=1, keepdims=True)
            mean_anchor = jnp.sum(hidden * weights, axis=1, keepdims=True) / jnp.clip(denom, min=1.0)
            valid_batch = jnp.squeeze(denom, axis=-1) > 0
            default_anchor = jnp.broadcast_to(mean_anchor, hidden.shape)
            return jnp.where(valid_batch[..., None], default_anchor, hidden)

        if self.config.anchor_mode == "learned":
            if self.learned_anchor is None:
                raise RuntimeError("learned anchor mode requires a learned anchor parameter.")
            learned_anchor = self.ops.l2_normalize(jnp.asarray(self.learned_anchor, dtype=hidden.dtype)).reshape(1, 1, -1)
            return jnp.broadcast_to(learned_anchor, hidden.shape)

        if self.config.anchor_mode in {"previous_layer", "external"}:
            raise ValueError(f"anchor must be provided when anchor_mode is {self.config.anchor_mode!r}.")

        raise ValueError(f"Unsupported anchor_mode {self.config.anchor_mode!r}.")

    def _score_memories(self, hidden: Array, memory: Array) -> Array:
        """Score a memory bank against the current hidden states."""

        if self.config.scorer == "dot":
            return dot_product_scores(hidden, memory, beta=self.config.beta)
        if self.config.scorer == "bilinear":
            if self.bilinear_weight is None:
                raise RuntimeError("bilinear scorer requires bilinear weights.")
            return bilinear_scores(hidden, memory, weight=jnp.asarray(self.bilinear_weight, dtype=hidden.dtype), beta=self.config.beta)
        if self.config.scorer == "mlp":
            if self.scorer_params is None:
                raise RuntimeError("mlp scorer requires scorer_params.")
            return mlp_scores(hidden, memory, scorer_params=self.scorer_params, beta=self.config.beta)
        raise ValueError(f"Unsupported scorer {self.config.scorer!r}.")

    def _gate_alpha(self, hidden: Array) -> Array:
        """Resolve the scalar gate alpha for the current step."""

        if not self.config.use_gated_residual:
            return jnp.asarray(1.0, dtype=hidden.dtype)
        if self.gate_parameter is None:
            return jnp.asarray(self.config.gate_init, dtype=hidden.dtype)
        return jnn.sigmoid(jnp.asarray(self.gate_parameter, dtype=hidden.dtype))

    def _stack_step_metrics(self, metrics: list[GRABMetrics]) -> GRABMetrics:
        """Stack same-shaped metrics across recurrent steps."""

        return {name: jnp.stack([step[name] for step in metrics], axis=0) for name in metrics[0]}

    def _squeeze_sequence_metrics(self, metrics: GRABMetrics) -> GRABMetrics:
        """Squeeze sequence-length-1 metrics for batch-only inputs."""

        squeezed: GRABMetrics = {}
        for name, value in metrics.items():
            if value.ndim >= 2 and value.shape[-1] == self.config.num_memories:
                squeezed[name] = value
                continue
            if value.ndim >= 2 and value.shape[-1] == 1:
                squeezed[name] = jnp.squeeze(value, axis=-1)
                continue
            if value.ndim >= 3 and value.shape[-2] == 1:
                squeezed[name] = jnp.squeeze(value, axis=-2)
                continue
            if value.ndim >= 3 and value.shape[0] == self.config.num_steps and value.shape[2] == 1:
                squeezed[name] = jnp.squeeze(value, axis=2)
                continue
            squeezed[name] = value
        return squeezed

    def _cosine_similarity(self, x: Array, y: Array) -> Array:
        """Compute cosine similarity along the hidden dimension."""

        x_unit = self.ops.l2_normalize(x)
        y_unit = self.ops.l2_normalize(y)
        return jnp.sum(x_unit * y_unit, axis=-1)

    @staticmethod
    def _probability_to_logit(probability: float) -> float:
        """Map a probability in ``[0, 1]`` to a stable logit."""

        clipped = min(max(probability, 1e-6), 1.0 - 1e-6)
        return math.log(clipped / (1.0 - clipped))
