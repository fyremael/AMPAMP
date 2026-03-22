from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn

from .config import GRABConfig
from .cs_grab import CSGRAB
from .hs_grab import HSGRAB
from .hybrid import HybridGRAB


def _normalize(x: Tensor, eps: float = 1e-8) -> Tensor:
    """Normalize vectors along the final axis."""

    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def _build_problem(
    *,
    num_memories: int,
    feature_dim: int,
    hidden_dim: int,
    train_size: int,
    eval_size: int,
    noise_scale: float,
    generator: torch.Generator,
) -> dict[str, Tensor]:
    """Create a synthetic retrieval and routing problem with fixed train/eval splits."""

    feature_prototypes = _normalize(torch.randn(num_memories, feature_dim, generator=generator))
    memory = _normalize(torch.randn(num_memories, hidden_dim, generator=generator))

    train_labels = torch.randint(num_memories, (train_size,), generator=generator)
    eval_labels = torch.randint(num_memories, (eval_size,), generator=generator)
    train_features = feature_prototypes[train_labels] + (noise_scale * torch.randn(train_size, feature_dim, generator=generator))
    eval_features = feature_prototypes[eval_labels] + (noise_scale * torch.randn(eval_size, feature_dim, generator=generator))

    return {
        "memory": memory,
        "train_features": train_features,
        "train_labels": train_labels,
        "eval_features": eval_features,
        "eval_labels": eval_labels,
    }


def _append_history(history: dict[str, list[float]], metrics: dict[str, float]) -> None:
    """Append scalar metrics to a mutable history dictionary."""

    for name, value in metrics.items():
        history.setdefault(name, []).append(float(value))


def _tensor_accuracy(coeffs: Tensor, labels: Tensor) -> Tensor:
    """Compute top-1 accuracy for coefficient vectors."""

    return (coeffs.argmax(dim=-1) == labels).to(dtype=coeffs.dtype)


def _clone_trainable_parameters(model: nn.Module) -> list[Tensor]:
    """Clone trainable parameter tensors before an optimizer step."""

    return [parameter.detach().clone() for parameter in model.parameters() if parameter.requires_grad]


def _ensure_finite_loss(loss: Tensor) -> None:
    """Fail fast if training produces a non-finite loss."""

    if not torch.isfinite(loss).item():
        raise RuntimeError(f"Non-finite loss encountered during training: {float(loss.detach().item())}.")


def _ensure_finite_gradients(model: nn.Module) -> None:
    """Fail fast if backpropagation produces non-finite gradients."""

    invalid_parameters = [
        name
        for name, parameter in model.named_parameters()
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all().item()
    ]
    if invalid_parameters:
        joined = ", ".join(invalid_parameters)
        raise RuntimeError(f"Non-finite gradients encountered for parameters: {joined}.")


def _collect_optimizer_step_metrics(
    model: nn.Module,
    *,
    parameter_snapshots: list[Tensor],
    pre_clip_grad_norm: float,
    max_grad_norm: float,
    optimizer: torch.optim.Optimizer,
) -> dict[str, float]:
    """Summarize one optimizer step using parameter, gradient, and update statistics."""

    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if len(parameter_snapshots) != len(trainable_parameters):
        raise RuntimeError("Parameter snapshot count does not match the current trainable parameter count.")

    parameter_norm_sq = 0.0
    post_step_parameter_norm_sq = 0.0
    update_norm_sq = 0.0
    clipped_grad_norm_sq = 0.0
    max_gradient_abs = 0.0
    max_update_abs = 0.0
    finite_gradient_entries = 0
    total_gradient_entries = 0
    parameters_with_grad = 0
    total_trainable_entries = 0

    for snapshot, parameter in zip(parameter_snapshots, trainable_parameters):
        total_trainable_entries += parameter.numel()
        parameter_norm_sq += float(snapshot.pow(2).sum().item())
        post_step_parameter_norm_sq += float(parameter.detach().pow(2).sum().item())

        update = parameter.detach() - snapshot
        update_norm_sq += float(update.pow(2).sum().item())
        if update.numel() > 0:
            max_update_abs = max(max_update_abs, float(update.abs().max().item()))

        if parameter.grad is None:
            continue

        parameters_with_grad += 1
        grad = parameter.grad.detach()
        clipped_grad_norm_sq += float(grad.pow(2).sum().item())
        total_gradient_entries += grad.numel()
        finite_gradient_entries += int(torch.isfinite(grad).sum().item())
        if grad.numel() > 0:
            max_gradient_abs = max(max_gradient_abs, float(grad.abs().max().item()))

    parameter_norm = math.sqrt(parameter_norm_sq)
    clipped_grad_norm = math.sqrt(clipped_grad_norm_sq)
    update_norm = math.sqrt(update_norm_sq)
    clip_fraction = 1.0
    if pre_clip_grad_norm > max_grad_norm > 0.0:
        clip_fraction = max_grad_norm / pre_clip_grad_norm

    learning_rates = [float(param_group["lr"]) for param_group in optimizer.param_groups]
    return {
        "pre_clip_grad_norm": float(pre_clip_grad_norm),
        "clipped_grad_norm": float(clipped_grad_norm),
        "clip_fraction": float(clip_fraction),
        "was_clipped": float(pre_clip_grad_norm > max_grad_norm),
        "parameter_norm": float(parameter_norm),
        "post_step_parameter_norm": float(math.sqrt(post_step_parameter_norm_sq)),
        "update_norm": float(update_norm),
        "update_to_parameter_ratio": float(update_norm / max(parameter_norm, 1e-12)),
        "max_gradient_abs": float(max_gradient_abs),
        "max_update_abs": float(max_update_abs),
        "gradient_finite_fraction": float(finite_gradient_entries / max(total_gradient_entries, 1)),
        "parameters_with_grad_fraction": float(parameters_with_grad / max(len(trainable_parameters), 1)),
        "trainable_parameter_count": float(total_trainable_entries),
        "learning_rate": float(sum(learning_rates) / max(len(learning_rates), 1)),
    }


def _summarize_optimizer_history(optimizer_history: dict[str, list[float]]) -> dict[str, float]:
    """Collapse per-step optimizer traces into a compact scalar summary."""

    if not optimizer_history:
        return {}

    return {
        "max_pre_clip_grad_norm": max(optimizer_history["pre_clip_grad_norm"]),
        "max_clipped_grad_norm": max(optimizer_history["clipped_grad_norm"]),
        "min_clip_fraction": min(optimizer_history["clip_fraction"]),
        "num_clipped_steps": float(sum(optimizer_history["was_clipped"])),
        "max_update_norm": max(optimizer_history["update_norm"]),
        "max_update_to_parameter_ratio": max(optimizer_history["update_to_parameter_ratio"]),
        "final_post_step_parameter_norm": optimizer_history["post_step_parameter_norm"][-1],
        "mean_gradient_finite_fraction": sum(optimizer_history["gradient_finite_fraction"]) / len(
            optimizer_history["gradient_finite_fraction"]
        ),
        "mean_parameters_with_grad_fraction": sum(optimizer_history["parameters_with_grad_fraction"]) / len(
            optimizer_history["parameters_with_grad_fraction"]
        ),
        "trainable_parameter_count": optimizer_history["trainable_parameter_count"][-1],
    }


class _ToyHSRetrievalModel(nn.Module):
    """Small end-to-end model that feeds learned hidden states into HS-GRAB."""

    def __init__(self, feature_dim: int, hidden_dim: int, num_memories: int) -> None:
        super().__init__()
        self.hidden_head = nn.Linear(feature_dim, hidden_dim)
        self.hs_grab = HSGRAB(
            GRABConfig(
                hidden_dim=hidden_dim,
                num_memories=num_memories,
                num_steps=2,
                beta=6.0,
                gate_init=0.1,
                learnable_gate=True,
                anchor_mode="learned",
                scorer="bilinear",
            )
        )
        nn.init.normal_(self.hidden_head.weight, mean=0.0, std=0.2)
        nn.init.zeros_(self.hidden_head.bias)
        nn.init.normal_(self.hs_grab.bilinear_weight, mean=0.0, std=0.25)

    def forward(self, features: Tensor, memory: Tensor) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Return hidden inputs, HS outputs, and HS metrics."""

        hidden_input = self.hidden_head(features)
        hidden_output, metrics = self.hs_grab(hidden_input, memory)
        return hidden_input, hidden_output, metrics


class _ToyCSRouterModel(nn.Module):
    """Small end-to-end model that learns logits consumed by CSGRAB."""

    def __init__(self, feature_dim: int, num_memories: int) -> None:
        super().__init__()
        self.base_head = nn.Linear(feature_dim, num_memories)
        self.mark_head = nn.Linear(feature_dim, num_memories)
        self.cs_grab = CSGRAB(
            GRABConfig(
                hidden_dim=max(feature_dim, num_memories),
                num_memories=num_memories,
                num_steps=3,
                eta=1.0,
                lambda_base=1.0,
                tau=1.5,
                temperature=0.75,
                use_entropy_reg=True,
                entropy_reg_weight=0.3,
                use_load_balance_reg=True,
                load_balance_reg_weight=0.5,
                metrics_top_k=1,
            )
        )
        nn.init.zeros_(self.base_head.weight)
        nn.init.zeros_(self.base_head.bias)
        nn.init.zeros_(self.mark_head.weight)
        nn.init.zeros_(self.mark_head.bias)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Return coefficients, logits, and CS metrics."""

        base_logits = self.base_head(features)
        mark_signal = self.mark_head(features)
        return self.cs_grab(base_logits, mark_signal)


class _ToyHybridRetrievalModel(nn.Module):
    """Small end-to-end model that learns hidden states and routing signals for HybridGRAB."""

    def __init__(self, feature_dim: int, hidden_dim: int, num_memories: int) -> None:
        super().__init__()
        self.hidden_head = nn.Linear(feature_dim, hidden_dim)
        self.base_head = nn.Linear(feature_dim, num_memories)
        self.mark_head = nn.Linear(feature_dim, num_memories)
        self.hybrid = HybridGRAB(
            GRABConfig(
                hidden_dim=hidden_dim,
                num_memories=num_memories,
                num_steps=2,
                eta=1.0,
                lambda_base=1.0,
                tau=0.5,
                temperature=0.8,
                gate_init=0.1,
                learnable_gate=True,
                anchor_mode="learned",
                metrics_top_k=1,
            )
        )
        nn.init.normal_(self.hidden_head.weight, mean=0.0, std=0.2)
        nn.init.zeros_(self.hidden_head.bias)
        nn.init.zeros_(self.base_head.weight)
        nn.init.zeros_(self.base_head.bias)
        nn.init.zeros_(self.mark_head.weight)
        nn.init.zeros_(self.mark_head.bias)

    def forward(
        self,
        features: Tensor,
        memory: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Tensor]]:
        """Return hidden inputs, Hybrid outputs, coefficients, logits, and metrics."""

        hidden_input = self.hidden_head(features)
        base_logits = self.base_head(features)
        mark_signal = self.mark_head(features)
        hidden_output, coeffs, logits, metrics = self.hybrid(hidden_input, memory, base_logits, mark_signal)
        return hidden_input, hidden_output, coeffs, logits, metrics


def _evaluate_hs_model(
    model: _ToyHSRetrievalModel,
    *,
    features: Tensor,
    labels: Tensor,
    memory: Tensor,
) -> tuple[Tensor, dict[str, float]]:
    """Evaluate HS training loss and summary metrics on a fixed batch."""

    hidden_input, hidden_output, metrics = model(features, memory)
    normalized_input = _normalize(hidden_input)
    targets = memory[labels]
    coeffs = metrics["coeffs"]
    if coeffs.ndim == 3 and coeffs.shape[1] == 1:
        coeffs = coeffs.squeeze(1)
    target_mass = coeffs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    input_cosine = (normalized_input * targets).sum(dim=-1)
    output_cosine = (hidden_output * targets).sum(dim=-1)
    nll = -torch.log(target_mass.clamp_min(1e-8))
    loss = (1.0 - output_cosine).mean() + (0.25 * nll.mean())

    return loss, {
        "loss": float(loss.item()),
        "input_cosine_mean": float(input_cosine.mean().item()),
        "output_cosine_mean": float(output_cosine.mean().item()),
        "target_mass_mean": float(target_mass.mean().item()),
        "target_accuracy_mean": float(_tensor_accuracy(coeffs, labels).mean().item()),
        "gate_alpha_mean": float(metrics["gate_alpha"].mean().item()),
        "coeff_entropy_mean": float(metrics["coeff_entropy"].mean().item()),
    }


def _evaluate_cs_model(
    model: _ToyCSRouterModel,
    *,
    features: Tensor,
    labels: Tensor,
) -> tuple[Tensor, dict[str, float]]:
    """Evaluate CS training loss and summary metrics on a fixed batch."""

    coeffs, _, metrics = model(features)
    target_mass = coeffs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    loss = -torch.log(target_mass.clamp_min(1e-8)).mean()

    return loss, {
        "loss": float(loss.item()),
        "target_mass_mean": float(target_mass.mean().item()),
        "target_accuracy_mean": float(_tensor_accuracy(coeffs, labels).mean().item()),
        "coeff_entropy_mean": float(metrics["coeff_entropy"].mean().item()),
        "top_k_mass_mean": float(metrics["top_k_mass"].mean().item()),
    }


def _evaluate_hybrid_model(
    model: _ToyHybridRetrievalModel,
    *,
    features: Tensor,
    labels: Tensor,
    memory: Tensor,
) -> tuple[Tensor, dict[str, float]]:
    """Evaluate Hybrid training loss and summary metrics on a fixed batch."""

    hidden_input, hidden_output, coeffs, _, metrics = model(features, memory)
    normalized_input = _normalize(hidden_input)
    targets = memory[labels]
    target_mass = coeffs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    input_cosine = (normalized_input * targets).sum(dim=-1)
    output_cosine = (hidden_output * targets).sum(dim=-1)
    nll = -torch.log(target_mass.clamp_min(1e-8))
    loss = (1.0 - output_cosine).mean() + (0.25 * nll.mean())

    return loss, {
        "loss": float(loss.item()),
        "input_cosine_mean": float(input_cosine.mean().item()),
        "output_cosine_mean": float(output_cosine.mean().item()),
        "target_mass_mean": float(target_mass.mean().item()),
        "target_accuracy_mean": float(_tensor_accuracy(coeffs, labels).mean().item()),
        "gate_alpha_mean": float(metrics["hs_gate_alpha"].mean().item()),
        "coeff_entropy_mean": float(metrics["cs_coeff_entropy"].mean().item()),
    }


def _train_model(
    model: nn.Module,
    *,
    optimizer: torch.optim.Optimizer,
    steps: int,
    evaluate,
    grad_clip_max_norm: float,
) -> tuple[dict[str, list[float]], dict[str, list[float]], dict[str, float], dict[str, float], dict[str, float]]:
    """Run a deterministic full-batch training loop and return history plus endpoints."""

    history: dict[str, list[float]] = {}
    optimizer_history: dict[str, list[float]] = {}
    model.eval()
    with torch.no_grad():
        _, initial_metrics = evaluate()

    for _ in range(steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        parameter_snapshots = _clone_trainable_parameters(model)
        loss, train_metrics = evaluate()
        _ensure_finite_loss(loss)
        loss.backward()
        _ensure_finite_gradients(model)
        pre_clip_grad_norm = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm).detach().item()
        )
        optimizer.step()
        optimizer_metrics = _collect_optimizer_step_metrics(
            model,
            parameter_snapshots=parameter_snapshots,
            pre_clip_grad_norm=pre_clip_grad_norm,
            max_grad_norm=grad_clip_max_norm,
            optimizer=optimizer,
        )
        _append_history(history, train_metrics)
        _append_history(optimizer_history, optimizer_metrics)

    model.eval()
    with torch.no_grad():
        _, final_metrics = evaluate()
    optimizer_summary = _summarize_optimizer_history(optimizer_history)
    return history, optimizer_history, initial_metrics, final_metrics, optimizer_summary


def run_toy_hs_grab_training(
    *,
    seed: int = 101,
    steps: int = 60,
    lr: float = 5e-2,
    grad_clip_max_norm: float = 1.0,
    feature_dim: int = 10,
    hidden_dim: int = 8,
    num_memories: int = 5,
    train_size: int = 96,
    eval_size: int = 96,
    noise_scale: float = 0.45,
) -> dict[str, Any]:
    """Train a small HS-GRAB retrieval model and return history plus summary metrics."""

    if grad_clip_max_norm <= 0.0:
        raise ValueError("grad_clip_max_norm must be positive.")

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    problem = _build_problem(
        num_memories=num_memories,
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        train_size=train_size,
        eval_size=eval_size,
        noise_scale=noise_scale,
        generator=generator,
    )
    model = _ToyHSRetrievalModel(feature_dim=feature_dim, hidden_dim=hidden_dim, num_memories=num_memories)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.eval()
    with torch.no_grad():
        _, initial_eval_metrics = _evaluate_hs_model(
            model,
            features=problem["eval_features"],
            labels=problem["eval_labels"],
            memory=problem["memory"],
        )

    history, optimizer_history, initial_metrics, final_metrics, optimizer_summary = _train_model(
        model,
        optimizer=optimizer,
        steps=steps,
        evaluate=lambda: _evaluate_hs_model(
            model,
            features=problem["train_features"],
            labels=problem["train_labels"],
            memory=problem["memory"],
        ),
        grad_clip_max_norm=grad_clip_max_norm,
    )
    model.eval()
    with torch.no_grad():
        _, final_eval_metrics = _evaluate_hs_model(
            model,
            features=problem["eval_features"],
            labels=problem["eval_labels"],
            memory=problem["memory"],
        )
    return {
        "history": history,
        "optimizer_history": optimizer_history,
        "optimizer_summary": optimizer_summary,
        "summary": {
            "initial_train_loss": initial_metrics["loss"],
            "final_train_loss": final_metrics["loss"],
            "initial_train_output_cosine_mean": initial_metrics["output_cosine_mean"],
            "final_train_output_cosine_mean": final_metrics["output_cosine_mean"],
            "initial_train_target_mass_mean": initial_metrics["target_mass_mean"],
            "final_train_target_mass_mean": final_metrics["target_mass_mean"],
            "final_train_target_accuracy_mean": final_metrics["target_accuracy_mean"],
            "initial_eval_loss": initial_eval_metrics["loss"],
            "final_eval_loss": final_eval_metrics["loss"],
            "initial_eval_output_cosine_mean": initial_eval_metrics["output_cosine_mean"],
            "final_eval_output_cosine_mean": final_eval_metrics["output_cosine_mean"],
            "initial_eval_target_mass_mean": initial_eval_metrics["target_mass_mean"],
            "final_eval_target_mass_mean": final_eval_metrics["target_mass_mean"],
            "final_eval_target_accuracy_mean": final_eval_metrics["target_accuracy_mean"],
        },
        "training": {
            "seed": seed,
            "steps": steps,
            "lr": lr,
            "grad_clip_max_norm": grad_clip_max_norm,
            "train_size": train_size,
            "eval_size": eval_size,
            "noise_scale": noise_scale,
        },
    }


def run_toy_cs_grab_training(
    *,
    seed: int = 202,
    steps: int = 60,
    lr: float = 6e-2,
    grad_clip_max_norm: float = 1.0,
    feature_dim: int = 10,
    num_memories: int = 5,
    train_size: int = 128,
    eval_size: int = 128,
    noise_scale: float = 0.45,
) -> dict[str, Any]:
    """Train a small CSGRAB routing model and return history plus summary metrics."""

    if grad_clip_max_norm <= 0.0:
        raise ValueError("grad_clip_max_norm must be positive.")

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    problem = _build_problem(
        num_memories=num_memories,
        feature_dim=feature_dim,
        hidden_dim=max(feature_dim, num_memories),
        train_size=train_size,
        eval_size=eval_size,
        noise_scale=noise_scale,
        generator=generator,
    )
    model = _ToyCSRouterModel(feature_dim=feature_dim, num_memories=num_memories)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.eval()
    with torch.no_grad():
        _, initial_eval_metrics = _evaluate_cs_model(
            model,
            features=problem["eval_features"],
            labels=problem["eval_labels"],
        )

    history, optimizer_history, initial_metrics, final_metrics, optimizer_summary = _train_model(
        model,
        optimizer=optimizer,
        steps=steps,
        evaluate=lambda: _evaluate_cs_model(
            model,
            features=problem["train_features"],
            labels=problem["train_labels"],
        ),
        grad_clip_max_norm=grad_clip_max_norm,
    )
    model.eval()
    with torch.no_grad():
        _, final_eval_metrics = _evaluate_cs_model(
            model,
            features=problem["eval_features"],
            labels=problem["eval_labels"],
        )

    return {
        "history": history,
        "optimizer_history": optimizer_history,
        "optimizer_summary": optimizer_summary,
        "summary": {
            "initial_train_loss": initial_metrics["loss"],
            "final_train_loss": final_metrics["loss"],
            "initial_train_target_mass_mean": initial_metrics["target_mass_mean"],
            "final_train_target_mass_mean": final_metrics["target_mass_mean"],
            "initial_train_target_accuracy_mean": initial_metrics["target_accuracy_mean"],
            "final_train_target_accuracy_mean": final_metrics["target_accuracy_mean"],
            "initial_eval_loss": initial_eval_metrics["loss"],
            "final_eval_loss": final_eval_metrics["loss"],
            "initial_eval_target_mass_mean": initial_eval_metrics["target_mass_mean"],
            "final_eval_target_mass_mean": final_eval_metrics["target_mass_mean"],
            "initial_eval_target_accuracy_mean": initial_eval_metrics["target_accuracy_mean"],
            "final_eval_target_accuracy_mean": final_eval_metrics["target_accuracy_mean"],
            "final_eval_entropy_mean": final_eval_metrics["coeff_entropy_mean"],
        },
        "training": {
            "seed": seed,
            "steps": steps,
            "lr": lr,
            "grad_clip_max_norm": grad_clip_max_norm,
            "train_size": train_size,
            "eval_size": eval_size,
            "noise_scale": noise_scale,
        },
    }


def run_toy_hybrid_grab_training(
    *,
    seed: int = 303,
    steps: int = 70,
    lr: float = 5e-2,
    grad_clip_max_norm: float = 1.0,
    feature_dim: int = 10,
    hidden_dim: int = 8,
    num_memories: int = 5,
    train_size: int = 96,
    eval_size: int = 96,
    noise_scale: float = 0.45,
) -> dict[str, Any]:
    """Train a small HybridGRAB retrieval model and return history plus summary metrics."""

    if grad_clip_max_norm <= 0.0:
        raise ValueError("grad_clip_max_norm must be positive.")

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    problem = _build_problem(
        num_memories=num_memories,
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        train_size=train_size,
        eval_size=eval_size,
        noise_scale=noise_scale,
        generator=generator,
    )
    model = _ToyHybridRetrievalModel(feature_dim=feature_dim, hidden_dim=hidden_dim, num_memories=num_memories)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.eval()
    with torch.no_grad():
        _, initial_eval_metrics = _evaluate_hybrid_model(
            model,
            features=problem["eval_features"],
            labels=problem["eval_labels"],
            memory=problem["memory"],
        )

    history, optimizer_history, initial_metrics, final_metrics, optimizer_summary = _train_model(
        model,
        optimizer=optimizer,
        steps=steps,
        evaluate=lambda: _evaluate_hybrid_model(
            model,
            features=problem["train_features"],
            labels=problem["train_labels"],
            memory=problem["memory"],
        ),
        grad_clip_max_norm=grad_clip_max_norm,
    )
    model.eval()
    with torch.no_grad():
        _, final_eval_metrics = _evaluate_hybrid_model(
            model,
            features=problem["eval_features"],
            labels=problem["eval_labels"],
            memory=problem["memory"],
        )

    return {
        "history": history,
        "optimizer_history": optimizer_history,
        "optimizer_summary": optimizer_summary,
        "summary": {
            "initial_train_loss": initial_metrics["loss"],
            "final_train_loss": final_metrics["loss"],
            "initial_train_input_cosine_mean": initial_metrics["input_cosine_mean"],
            "initial_train_output_cosine_mean": initial_metrics["output_cosine_mean"],
            "final_train_input_cosine_mean": final_metrics["input_cosine_mean"],
            "final_train_output_cosine_mean": final_metrics["output_cosine_mean"],
            "initial_train_target_mass_mean": initial_metrics["target_mass_mean"],
            "final_train_target_mass_mean": final_metrics["target_mass_mean"],
            "final_train_target_accuracy_mean": final_metrics["target_accuracy_mean"],
            "initial_eval_loss": initial_eval_metrics["loss"],
            "final_eval_loss": final_eval_metrics["loss"],
            "initial_eval_output_cosine_mean": initial_eval_metrics["output_cosine_mean"],
            "final_eval_output_cosine_mean": final_eval_metrics["output_cosine_mean"],
            "initial_eval_target_mass_mean": initial_eval_metrics["target_mass_mean"],
            "final_eval_target_mass_mean": final_eval_metrics["target_mass_mean"],
            "final_eval_target_accuracy_mean": final_eval_metrics["target_accuracy_mean"],
        },
        "training": {
            "seed": seed,
            "steps": steps,
            "lr": lr,
            "grad_clip_max_norm": grad_clip_max_norm,
            "train_size": train_size,
            "eval_size": eval_size,
            "noise_scale": noise_scale,
        },
    }


__all__ = [
    "run_toy_hs_grab_training",
    "run_toy_cs_grab_training",
    "run_toy_hybrid_grab_training",
]
