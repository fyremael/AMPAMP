from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .config import GRABConfig
from .householder import HouseholderOps
from .metrics import GRABMetrics
from .retrieval import (
    bilinear_scores,
    dot_product_scores,
    mlp_scores,
    retrieve_direction,
)


class HSGRAB(nn.Module):
    """Hyperspherical GRAB module operating on normalized hidden states."""

    def __init__(self, config: GRABConfig):
        super().__init__()
        self.config = config
        self.ops = HouseholderOps(eps=config.eps, eps_dir=config.eps_dir)

        self.learned_anchor: nn.Parameter | None = None
        if config.anchor_mode == "learned":
            anchor = torch.zeros(config.hidden_dim)
            anchor[0] = 1.0
            self.learned_anchor = nn.Parameter(anchor)

        self.bilinear_weight: nn.Parameter | None = None
        if config.scorer == "bilinear":
            self.bilinear_weight = nn.Parameter(torch.eye(config.hidden_dim))

        self.scorer_mlp: nn.Module | None = None
        if config.scorer == "mlp":
            scorer_hidden_dim = config.scorer_hidden_dim or config.hidden_dim
            self.scorer_mlp = nn.Sequential(
                nn.Linear(config.hidden_dim * 2, scorer_hidden_dim),
                nn.Tanh(),
                nn.Linear(scorer_hidden_dim, 1),
            )

        self.gate_parameter: nn.Parameter | None = None
        if config.use_gated_residual and config.learnable_gate:
            self.gate_parameter = nn.Parameter(
                torch.tensor(self._probability_to_logit(config.gate_init), dtype=torch.float32)
            )

    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        anchor: Tensor | None = None,
        mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
    ) -> tuple[Tensor, GRABMetrics]:
        """Run recurrent HS-GRAB updates and return ``(hidden, metrics)``."""

        hidden, squeeze_sequence = self._prepare_hidden(x)
        token_mask = self._prepare_token_mask(mask, batch_size=hidden.shape[0], seq_len=hidden.shape[1], device=hidden.device)
        memory_bank = self._prepare_memory(memory, batch_size=hidden.shape[0], device=hidden.device, dtype=hidden.dtype)
        prepared_memory_mask = self._prepare_memory_mask(
            memory_mask,
            batch_size=hidden.shape[0],
            num_memories=memory_bank.shape[1],
            device=hidden.device,
        )
        prepared_anchor = None if anchor is None else self._prepare_anchor_tensor(anchor, target_shape=hidden.shape, device=hidden.device, dtype=hidden.dtype)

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
        final_metrics["num_steps"] = torch.tensor(self.config.num_steps, device=hidden.device)

        if squeeze_sequence:
            current_hidden = current_hidden.squeeze(1)
            final_metrics = self._squeeze_sequence_metrics(final_metrics)
        return current_hidden, final_metrics

    def forward_from_retrieval(
        self,
        x: Tensor,
        retrieved: Tensor,
        anchor: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, GRABMetrics]:
        """Run HS-GRAB from a prepared retrieved direction and return ``(hidden, metrics)``."""

        hidden, squeeze_sequence = self._prepare_hidden(x)
        token_mask = self._prepare_token_mask(
            mask,
            batch_size=hidden.shape[0],
            seq_len=hidden.shape[1],
            device=hidden.device,
        )
        prepared_anchor = (
            None
            if anchor is None
            else self._prepare_anchor_tensor(
                anchor,
                target_shape=hidden.shape,
                device=hidden.device,
                dtype=hidden.dtype,
            )
        )
        prepared_retrieved = self._prepare_retrieved_tensor(
            retrieved,
            hidden=hidden,
            token_mask=token_mask,
        )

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
        final_metrics["num_steps"] = torch.tensor(self.config.num_steps, device=hidden.device)

        if squeeze_sequence:
            current_hidden = current_hidden.squeeze(1)
            final_metrics = self._squeeze_sequence_metrics(final_metrics)
        return current_hidden, final_metrics

    def _run_single_step(
        self,
        hidden: Tensor,
        memory: Tensor,
        anchor: Tensor | None,
        token_mask: Tensor,
        memory_mask: Tensor,
    ) -> tuple[Tensor, GRABMetrics]:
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
        hidden: Tensor,
        retrieved: Tensor,
        anchor: Tensor | None,
        token_mask: Tensor,
    ) -> tuple[Tensor, GRABMetrics]:
        """Run a single HS-GRAB step given a prepared retrieved direction."""

        resolved_anchor = self._resolve_anchor(hidden, anchor=anchor, token_mask=token_mask)
        resolved_anchor = torch.where(token_mask.unsqueeze(-1), resolved_anchor, hidden)

        reflected, reflection_metrics = self.ops.apply_two_reflections(
            hidden,
            hidden - retrieved,
            hidden - resolved_anchor,
        )

        alpha = self._gate_alpha(hidden)
        alpha_tensor = torch.full(
            hidden.shape[:-1],
            float(alpha.detach().item()),
            dtype=hidden.dtype,
            device=hidden.device,
        )
        mixed_hidden = reflected
        if self.config.use_gated_residual:
            mixed_hidden = ((1.0 - alpha) * hidden) + (alpha * reflected)
        next_hidden = self.ops.l2_normalize(mixed_hidden)
        next_hidden = torch.where(token_mask.unsqueeze(-1), next_hidden, hidden)

        input_cosine = self._cosine_similarity(hidden, retrieved)
        output_cosine = self._cosine_similarity(next_hidden, retrieved)
        skipped_mark = reflection_metrics["skipped_u"] & token_mask
        skipped_mix = reflection_metrics["skipped_v"] & token_mask

        metrics: GRABMetrics = {
            "retrieved": retrieved,
            "anchor": resolved_anchor,
            "input_norm": torch.linalg.vector_norm(hidden, dim=-1),
            "output_norm": torch.linalg.vector_norm(next_hidden, dim=-1),
            "retrieval_cosine": input_cosine,
            "cosine_delta": output_cosine - input_cosine,
            "gate_alpha": alpha_tensor,
            "skipped_mark": skipped_mark,
            "skipped_mix": skipped_mix,
            "num_skipped_mark": skipped_mark.to(dtype=torch.int32).sum(),
            "num_skipped_mix": skipped_mix.to(dtype=torch.int32).sum(),
            "retrieval_norm": torch.linalg.vector_norm(retrieved, dim=-1),
        }
        return next_hidden, metrics

    def _prepare_hidden(self, x: Tensor) -> tuple[Tensor, bool]:
        """Canonicalize hidden input to ``[B, L, D]`` and normalize it."""

        if x.ndim == 2:
            x = x.unsqueeze(1)
            squeeze_sequence = True
        elif x.ndim == 3:
            squeeze_sequence = False
        else:
            raise ValueError(
                f"x must have shape [B, D] or [B, L, D]; received {tuple(x.shape)}."
            )
        if x.shape[-1] != self.config.hidden_dim:
            raise ValueError(
                f"x hidden dimension {x.shape[-1]} does not match config.hidden_dim {self.config.hidden_dim}."
            )
        return self.ops.l2_normalize(x), squeeze_sequence

    def _prepare_memory(
        self,
        memory: Tensor,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Canonicalize memory input to ``[B, K, D]`` and normalize it."""

        if memory.ndim == 2:
            memory_bank = memory.unsqueeze(0).expand(batch_size, -1, -1)
        elif memory.ndim == 3 and memory.shape[0] == batch_size:
            memory_bank = memory
        else:
            raise ValueError(
                "memory must have shape [K, D] or [B, K, D]; "
                f"received {tuple(memory.shape)} for batch size {batch_size}."
            )
        if memory_bank.shape[-1] != self.config.hidden_dim:
            raise ValueError(
                f"memory hidden dimension {memory_bank.shape[-1]} does not match config.hidden_dim {self.config.hidden_dim}."
            )
        if memory_bank.shape[1] != self.config.num_memories:
            raise ValueError(
                f"memory contains {memory_bank.shape[1]} entries but config.num_memories is {self.config.num_memories}."
            )
        return self.ops.l2_normalize(memory_bank.to(device=device, dtype=dtype))

    def _prepare_token_mask(
        self,
        mask: Tensor | None,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> Tensor:
        """Broadcast token masks to ``[B, L]``."""

        if mask is None:
            return torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)

        mask = mask.to(dtype=torch.bool, device=device)
        if mask.ndim == 1:
            if mask.shape[0] != batch_size:
                raise ValueError("1D token masks must have shape [B].")
            mask = mask.unsqueeze(1)
        if mask.ndim != 2:
            raise ValueError("mask must have shape [B, L], [B, 1], [1, L], or [B].")
        try:
            broadcast_shape = torch.broadcast_shapes(mask.shape, (batch_size, seq_len))
        except RuntimeError as exc:
            raise ValueError(
                f"mask shape {mask.shape} is not broadcastable to {(batch_size, seq_len)}."
            ) from exc
        if broadcast_shape != (batch_size, seq_len):
            raise ValueError(
                f"mask shape {mask.shape} is not broadcastable to {(batch_size, seq_len)}."
            )
        return torch.broadcast_to(mask, (batch_size, seq_len))

    def _prepare_memory_mask(
        self,
        memory_mask: Tensor | None,
        batch_size: int,
        num_memories: int,
        device: torch.device,
    ) -> Tensor:
        """Broadcast memory masks to ``[B, K]``."""

        if memory_mask is None:
            return torch.ones(batch_size, num_memories, dtype=torch.bool, device=device)

        memory_mask = memory_mask.to(dtype=torch.bool, device=device)
        if memory_mask.ndim == 1:
            if memory_mask.shape[0] != num_memories:
                raise ValueError("1D memory masks must have shape [K].")
            memory_mask = memory_mask.unsqueeze(0)
        if memory_mask.ndim != 2:
            raise ValueError("memory_mask must have shape [K], [B, K], or [1, K].")
        try:
            broadcast_shape = torch.broadcast_shapes(memory_mask.shape, (batch_size, num_memories))
        except RuntimeError as exc:
            raise ValueError(
                f"memory_mask shape {memory_mask.shape} is not broadcastable to {(batch_size, num_memories)}."
            ) from exc
        if broadcast_shape != (batch_size, num_memories):
            raise ValueError(
                f"memory_mask shape {memory_mask.shape} is not broadcastable to {(batch_size, num_memories)}."
            )
        return torch.broadcast_to(memory_mask, (batch_size, num_memories))

    def _prepare_anchor_tensor(
        self,
        anchor: Tensor,
        target_shape: torch.Size,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Broadcast external anchors to match the hidden shape."""

        batch_size, seq_len, hidden_dim = target_shape
        anchor = anchor.to(device=device, dtype=dtype)

        if anchor.ndim == 1:
            if anchor.shape[0] != hidden_dim:
                raise ValueError("1D anchors must have shape [D].")
            anchor = anchor.view(1, 1, hidden_dim)
        elif anchor.ndim == 2:
            if anchor.shape[-1] != hidden_dim:
                raise ValueError("2D anchors must have shape [B, D] or [L, D].")
            if anchor.shape[0] == batch_size:
                anchor = anchor.unsqueeze(1)
            elif anchor.shape[0] == seq_len:
                anchor = anchor.unsqueeze(0)
            elif anchor.shape[0] == 1:
                anchor = anchor.unsqueeze(1)
            else:
                raise ValueError(
                    "2D anchors must match the batch size or sequence length in their first dimension."
                )
        elif anchor.ndim != 3:
            raise ValueError(
                "anchor must have shape [D], [B, D], [L, D], or [B, L, D]; "
                f"received {tuple(anchor.shape)}."
            )

        try:
            broadcast_shape = torch.broadcast_shapes(anchor.shape, target_shape)
        except RuntimeError as exc:
            raise ValueError(
                f"anchor shape {anchor.shape} is not broadcastable to {tuple(target_shape)}."
            ) from exc
        if broadcast_shape != target_shape:
            raise ValueError(
                f"anchor shape {anchor.shape} is not broadcastable to {tuple(target_shape)}."
            )
        return self.ops.l2_normalize(torch.broadcast_to(anchor, target_shape))

    def _prepare_retrieved_tensor(
        self,
        retrieved: Tensor,
        hidden: Tensor,
        token_mask: Tensor,
    ) -> Tensor:
        """Broadcast and normalize retrieved directions to match the hidden shape."""

        prepared = self._prepare_anchor_tensor(
            retrieved,
            target_shape=hidden.shape,
            device=hidden.device,
            dtype=hidden.dtype,
        )
        retrieved_norm = torch.linalg.vector_norm(prepared, dim=-1)
        use_hidden = (retrieved_norm < self.config.eps) | ~token_mask
        return torch.where(use_hidden.unsqueeze(-1), hidden, prepared)

    def _resolve_anchor(
        self,
        hidden: Tensor,
        anchor: Tensor | None,
        token_mask: Tensor,
    ) -> Tensor:
        """Resolve the anchor according to the configured anchor mode."""

        if anchor is not None:
            return anchor

        if self.config.anchor_mode == "sequence_mean":
            weights = token_mask.to(dtype=hidden.dtype, device=hidden.device).unsqueeze(-1)
            denom = weights.sum(dim=1, keepdim=True)
            mean_anchor = (hidden * weights).sum(dim=1, keepdim=True) / denom.clamp_min(1.0)
            valid_batch = denom.squeeze(-1) > 0
            default_anchor = mean_anchor.expand_as(hidden)
            return torch.where(valid_batch.unsqueeze(-1), default_anchor, hidden)

        if self.config.anchor_mode == "learned":
            if self.learned_anchor is None:
                raise RuntimeError("learned anchor mode requires a learned anchor parameter.")
            learned_anchor = self.ops.l2_normalize(self.learned_anchor).view(1, 1, -1)
            return torch.broadcast_to(learned_anchor.to(device=hidden.device, dtype=hidden.dtype), hidden.shape)

        if self.config.anchor_mode in {"previous_layer", "external"}:
            raise ValueError(
                f"anchor must be provided when anchor_mode is {self.config.anchor_mode!r}."
            )

        raise ValueError(f"Unsupported anchor_mode {self.config.anchor_mode!r}.")

    def _score_memories(self, hidden: Tensor, memory: Tensor) -> Tensor:
        """Score a memory bank against the current hidden states."""

        if self.config.scorer == "dot":
            return dot_product_scores(hidden, memory, beta=self.config.beta)
        if self.config.scorer == "bilinear":
            if self.bilinear_weight is None:
                raise RuntimeError("bilinear scorer requires bilinear weights.")
            return bilinear_scores(
                hidden,
                memory,
                weight=self.bilinear_weight.to(device=hidden.device, dtype=hidden.dtype),
                beta=self.config.beta,
            )
        if self.config.scorer == "mlp":
            if self.scorer_mlp is None:
                raise RuntimeError("mlp scorer requires an MLP scorer module.")
            return mlp_scores(hidden, memory, scorer=self.scorer_mlp, beta=self.config.beta)
        raise ValueError(f"Unsupported scorer {self.config.scorer!r}.")

    def _gate_alpha(self, hidden: Tensor) -> Tensor:
        """Resolve the scalar gate alpha for the current step."""

        if not self.config.use_gated_residual:
            return torch.tensor(1.0, device=hidden.device, dtype=hidden.dtype)
        if self.gate_parameter is None:
            return torch.tensor(self.config.gate_init, device=hidden.device, dtype=hidden.dtype)
        return torch.sigmoid(self.gate_parameter).to(device=hidden.device, dtype=hidden.dtype)

    def _stack_step_metrics(self, metrics: list[GRABMetrics]) -> GRABMetrics:
        """Stack same-shaped metrics across recurrent steps."""

        return {name: torch.stack([step[name] for step in metrics], dim=0) for name in metrics[0]}

    def _squeeze_sequence_metrics(self, metrics: GRABMetrics) -> GRABMetrics:
        """Squeeze sequence-length-1 metrics for batch-only inputs."""

        squeezed: GRABMetrics = {}
        for name, value in metrics.items():
            if value.ndim >= 2 and value.shape[-1] == self.config.num_memories:
                squeezed[name] = value
                continue
            if value.ndim >= 2 and value.shape[-1] == 1:
                squeezed[name] = value.squeeze(-1)
                continue
            if value.ndim >= 3 and value.shape[-2] == 1:
                squeezed[name] = value.squeeze(-2)
                continue
            if value.ndim >= 1 and value.shape[0] == self.config.num_steps and value.ndim >= 3 and value.shape[2] == 1:
                squeezed[name] = value.squeeze(2)
                continue
            squeezed[name] = value
        return squeezed

    def _cosine_similarity(self, x: Tensor, y: Tensor) -> Tensor:
        """Compute cosine similarity along the hidden dimension."""

        x_unit = self.ops.l2_normalize(x)
        y_unit = self.ops.l2_normalize(y)
        return (x_unit * y_unit).sum(dim=-1)

    @staticmethod
    def _probability_to_logit(probability: float) -> float:
        """Map a probability in ``[0, 1]`` to a stable logit."""

        clipped = min(max(probability, 1e-6), 1.0 - 1e-6)
        return math.log(clipped / (1.0 - clipped))
