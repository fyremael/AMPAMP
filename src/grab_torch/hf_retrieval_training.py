from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor, nn

from .config import GRABConfig
from .hf_retrieval import (
    _candidate_pool_diagnostics,
    _dense_topk_search,
    _module_variant_name,
    _rankings_from_indices,
    _summarize_numeric,
    _summarize_rankings,
    load_hf_retrieval_data,
)
from .hf_text import encode_texts
from .householder import l2_normalize
from .hs_grab import HSGRAB
from .hybrid import HybridGRAB
from .runner import load_grab_config_file
from .training_examples import (
    _clone_trainable_parameters,
    _collect_optimizer_step_metrics,
    _ensure_finite_gradients,
    _ensure_finite_loss,
    _summarize_optimizer_history,
)


_SUPPORTED_MODULES = {"hs", "hybrid"}
_SUPPORTED_ENCODERS = {"hash", "transformer"}


class _ProjectionEncoder(nn.Module):
    """Learned query and document projections shared by retrieval baselines."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.query_projection = nn.Linear(input_dim, hidden_dim)
        self.memory_projection = nn.Linear(input_dim, hidden_dim)
        _initialize_projection(self.query_projection)
        _initialize_projection(self.memory_projection)

    def encode_queries(self, features: Tensor) -> Tensor:
        """Project and normalize query features."""

        return l2_normalize(self.query_projection(features), eps=1e-8)

    def encode_memories(self, features: Tensor) -> Tensor:
        """Project and normalize document features."""

        return l2_normalize(self.memory_projection(features), eps=1e-8)


class _DenseRetrievalBaseline(nn.Module):
    """Trainable dense reranker with matched projection capacity."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.encoder = _ProjectionEncoder(input_dim=input_dim, hidden_dim=hidden_dim)

    def forward(self, query_features: Tensor, candidate_memory_features: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Return dense reranking scores and lightweight diagnostics."""

        query_repr = self.encoder.encode_queries(query_features)
        memory_repr = self.encoder.encode_memories(candidate_memory_features)
        scores = torch.einsum("bd,bkd->bk", query_repr, memory_repr)
        diagnostics = {
            "query_norm": torch.linalg.vector_norm(query_repr, dim=-1),
            "memory_norm": torch.linalg.vector_norm(memory_repr, dim=-1).mean(dim=-1),
        }
        return scores, diagnostics


class _HSRetrievalReranker(nn.Module):
    """Trainable HS-GRAB reranker over candidate document pools."""

    def __init__(self, input_dim: int, hidden_dim: int, config: GRABConfig) -> None:
        super().__init__()
        self.encoder = _ProjectionEncoder(input_dim=input_dim, hidden_dim=hidden_dim)
        self.hs_grab = HSGRAB(config)

    def forward(self, query_features: Tensor, candidate_memory_features: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Return HS reranking scores plus HS metrics."""

        query_repr = self.encoder.encode_queries(query_features)
        memory_repr = self.encoder.encode_memories(candidate_memory_features)
        hidden, metrics = self.hs_grab(query_repr, memory_repr)
        scores = torch.einsum("bd,bkd->bk", hidden, memory_repr)
        merged = dict(metrics)
        merged["scores"] = scores
        return scores, merged


class _HybridRetrievalReranker(nn.Module):
    """Trainable HybridGRAB reranker over candidate document pools."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        config: GRABConfig,
        *,
        mark_signal_mode: str,
        score_blend_init: float,
    ) -> None:
        super().__init__()
        self.encoder = _ProjectionEncoder(input_dim=input_dim, hidden_dim=hidden_dim)
        self.hybrid = HybridGRAB(config)
        self.mark_signal_mode = mark_signal_mode
        self.score_blend_logit = nn.Parameter(
            torch.tensor(_logit_from_probability(score_blend_init), dtype=torch.float32)
        )

    def _score_blend_alpha(self) -> Tensor:
        """Return the bounded residual-score interpolation weight."""

        return torch.sigmoid(self.score_blend_logit)

    def forward(self, query_features: Tensor, candidate_memory_features: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Return Hybrid reranking scores plus merged Hybrid metrics."""

        base_query = l2_normalize(query_features, eps=1e-8)
        base_memory = l2_normalize(candidate_memory_features, eps=1e-8)
        base_scores = torch.einsum("bd,bkd->bk", base_query, base_memory)
        query_repr = self.encoder.encode_queries(query_features)
        memory_repr = self.encoder.encode_memories(candidate_memory_features)
        base_logits = self.hybrid.config.beta * torch.einsum("bd,bkd->bk", query_repr, memory_repr)
        mark_signal = _build_mark_signal(base_logits, mode=self.mark_signal_mode)
        hidden, coeffs, logits, metrics = self.hybrid(query_repr, memory_repr, base_logits, mark_signal)
        hybrid_scores = torch.einsum("bd,bkd->bk", hidden, memory_repr)
        score_blend_alpha = self._score_blend_alpha().to(device=hybrid_scores.device, dtype=hybrid_scores.dtype)
        scores = base_scores + score_blend_alpha * (hybrid_scores - base_scores)
        merged = dict(metrics)
        merged["scores"] = scores
        merged["coeffs"] = coeffs
        merged["logits"] = logits
        merged["score_blend_alpha"] = torch.full(
            (scores.shape[0],),
            float(score_blend_alpha.detach().item()),
            device=scores.device,
            dtype=scores.dtype,
        )
        return scores, merged


def run_hf_retrieval_supervised_study(
    *,
    module_name: str,
    dataset_name: str = "mteb/scifact",
    config_path: str | Path | None = None,
    train_qrels_split: str = "train",
    eval_qrels_split: str = "test",
    encoder: str = "transformer",
    feature_dim: int = 256,
    hidden_dim: int | None = None,
    batch_size: int = 64,
    lowercase: bool = True,
    transformer_model_name: str = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
    max_length: int = 256,
    device: str | None = None,
    candidate_pool_size: int = 256,
    metrics_ks: Sequence[int] = (1, 3, 5, 10),
    primary_metric: str = "ndcg_at_10",
    train_epochs: int = 30,
    learning_rate: float = 5e-3,
    weight_decay: float = 1e-4,
    grad_clip_max_norm: float = 1.0,
    aux_loss_weight: float | None = None,
    max_train_queries: int | None = None,
    max_eval_queries: int | None = None,
    max_corpus_examples: int | None = None,
    mark_signal_mode: str = "similarity",
    hybrid_score_blend_init: float = 0.2,
    max_dense_score_elements: int = 25_000_000,
    seed: int = 7,
) -> dict[str, Any]:
    """Train a retrieval reranker on train qrels and compare it to a matched dense baseline."""

    module_name = module_name.lower()
    if module_name not in _SUPPORTED_MODULES:
        raise ValueError(f"module_name must be one of {sorted(_SUPPORTED_MODULES)}.")
    if encoder.lower() not in _SUPPORTED_ENCODERS:
        raise ValueError(f"encoder must be one of {sorted(_SUPPORTED_ENCODERS)}.")
    if not primary_metric.startswith(("ndcg_at_", "recall_at_", "mrr_at_")):
        raise ValueError("primary_metric must look like ndcg_at_10, recall_at_10, or mrr_at_10.")
    if candidate_pool_size < max(metrics_ks):
        raise ValueError(
            f"candidate_pool_size={candidate_pool_size} must be at least max(metrics_ks)={max(metrics_ks)}."
        )
    if train_epochs <= 0:
        raise ValueError("train_epochs must be positive.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if grad_clip_max_norm <= 0.0:
        raise ValueError("grad_clip_max_norm must be positive.")
    if not 0.0 <= hybrid_score_blend_init <= 1.0:
        raise ValueError("hybrid_score_blend_init must be between 0 and 1.")
    resolved_aux_loss_weight = _resolve_aux_loss_weight(module_name, aux_loss_weight)
    if resolved_aux_loss_weight < 0.0:
        raise ValueError("aux_loss_weight must be non-negative.")

    train_bundle = load_hf_retrieval_data(
        dataset_name,
        qrels_split=train_qrels_split,
        max_query_examples=max_train_queries,
        max_corpus_examples=max_corpus_examples,
        seed=seed,
    )
    eval_bundle = load_hf_retrieval_data(
        dataset_name,
        qrels_split=eval_qrels_split,
        max_query_examples=max_eval_queries,
        max_corpus_examples=max_corpus_examples,
        seed=seed + 1,
    )
    if set(train_bundle["corpus"]) != set(eval_bundle["corpus"]):
        raise ValueError("Train and eval retrieval bundles must expose the same corpus ids.")

    corpus_ids = list(train_bundle["corpus"])
    corpus_id_to_index = {corpus_id: index for index, corpus_id in enumerate(corpus_ids)}
    corpus_texts = [train_bundle["corpus"][corpus_id] for corpus_id in corpus_ids]
    train_query_ids = list(train_bundle["queries"])
    eval_query_ids = list(eval_bundle["queries"])
    train_query_texts = [train_bundle["queries"][query_id] for query_id in train_query_ids]
    eval_query_texts = [eval_bundle["queries"][query_id] for query_id in eval_query_ids]

    corpus_features = encode_texts(
        corpus_texts,
        encoder=encoder,
        feature_dim=feature_dim,
        batch_size=batch_size,
        lowercase=lowercase,
        transformer_model_name=transformer_model_name,
        max_length=max_length,
        device=device,
    )
    train_query_features = encode_texts(
        train_query_texts,
        encoder=encoder,
        feature_dim=feature_dim,
        batch_size=batch_size,
        lowercase=lowercase,
        transformer_model_name=transformer_model_name,
        max_length=max_length,
        device=device,
    )
    eval_query_features = encode_texts(
        eval_query_texts,
        encoder=encoder,
        feature_dim=feature_dim,
        batch_size=batch_size,
        lowercase=lowercase,
        transformer_model_name=transformer_model_name,
        max_length=max_length,
        device=device,
    )

    resolved_hidden_dim = hidden_dim or int(train_query_features.shape[-1])
    base_config = (
        load_grab_config_file(config_path)
        if config_path is not None
        else _default_supervised_retrieval_config(
            module_name,
            hidden_dim=resolved_hidden_dim,
            num_memories=candidate_pool_size,
        )
    )
    module_config = _adapt_supervised_retrieval_config(
        base_config,
        hidden_dim=resolved_hidden_dim,
        num_memories=candidate_pool_size,
    )
    resolved_primary_metric = _resolve_primary_metric(primary_metric, metrics_ks=metrics_ks)

    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    corpus_features = corpus_features.to(device=resolved_device, dtype=torch.float32)
    train_query_features = train_query_features.to(device=resolved_device, dtype=torch.float32)
    eval_query_features = eval_query_features.to(device=resolved_device, dtype=torch.float32)

    train_split = _prepare_supervised_split(
        split_name=train_qrels_split,
        corpus_ids=corpus_ids,
        corpus_id_to_index=corpus_id_to_index,
        query_ids=train_query_ids,
        qrels=train_bundle["qrels"],
        query_features=train_query_features,
        corpus_features=corpus_features,
        candidate_pool_size=candidate_pool_size,
        inject_positives=True,
        max_dense_score_elements=max_dense_score_elements,
        device=resolved_device,
    )
    eval_split = _prepare_supervised_split(
        split_name=eval_qrels_split,
        corpus_ids=corpus_ids,
        corpus_id_to_index=corpus_id_to_index,
        query_ids=eval_query_ids,
        qrels=eval_bundle["qrels"],
        query_features=eval_query_features,
        corpus_features=corpus_features,
        candidate_pool_size=candidate_pool_size,
        inject_positives=False,
        max_dense_score_elements=max_dense_score_elements,
        device=resolved_device,
    )

    dense_model = _DenseRetrievalBaseline(
        input_dim=int(train_query_features.shape[-1]),
        hidden_dim=resolved_hidden_dim,
    ).to(resolved_device)
    module_model = _build_supervised_module(
        module_name,
        input_dim=int(train_query_features.shape[-1]),
        hidden_dim=resolved_hidden_dim,
        config=module_config,
        mark_signal_mode=mark_signal_mode,
        hybrid_score_blend_init=hybrid_score_blend_init,
    ).to(resolved_device)

    dense_report = _train_supervised_variant(
        variant_name="dense_trained",
        model=dense_model,
        train_split=train_split,
        eval_split=eval_split,
        corpus_ids=corpus_ids,
        qrels_eval=eval_bundle["qrels"],
        metrics_ks=metrics_ks,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        grad_clip_max_norm=grad_clip_max_norm,
        train_epochs=train_epochs,
        batch_size=batch_size,
        aux_loss_weight=0.0,
        seed=seed,
        is_grab_variant=False,
        selection_metric=resolved_primary_metric,
    )
    module_report = _train_supervised_variant(
        variant_name=f"{_module_variant_name(module_name)}_trained",
        model=module_model,
        train_split=train_split,
        eval_split=eval_split,
        corpus_ids=corpus_ids,
        qrels_eval=eval_bundle["qrels"],
        metrics_ks=metrics_ks,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        grad_clip_max_norm=grad_clip_max_norm,
        train_epochs=train_epochs,
        batch_size=batch_size,
        aux_loss_weight=resolved_aux_loss_weight,
        seed=seed,
        is_grab_variant=True,
        selection_metric=resolved_primary_metric,
    )

    baseline_metrics = dense_report["eval_metrics"]
    module_metrics = module_report["eval_metrics"]
    improvement = float(module_metrics[resolved_primary_metric] - baseline_metrics[resolved_primary_metric])

    return {
        "metadata": {
            "backend": "torch",
            "study": "hf_retrieval_supervised",
            "module": module_name,
            "dataset_name": dataset_name,
            "train_qrels_split": train_qrels_split,
            "eval_qrels_split": eval_qrels_split,
            "encoder": encoder,
            "transformer_model_name": transformer_model_name if encoder == "transformer" else None,
            "feature_dim": int(train_query_features.shape[-1]),
            "hidden_dim": resolved_hidden_dim,
            "candidate_pool_size": candidate_pool_size,
            "metrics_ks": list(metrics_ks),
            "device": str(resolved_device),
        },
        "config": module_config.to_dict(),
        "training": {
            "train_epochs": train_epochs,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "grad_clip_max_norm": grad_clip_max_norm,
            "aux_loss_weight": resolved_aux_loss_weight,
            "hybrid_score_blend_init": hybrid_score_blend_init if module_name == "hybrid" else None,
            "seed": seed,
        },
        "candidate_pool_diagnostics": {
            "train": train_split["pool_diagnostics"],
            "eval": eval_split["pool_diagnostics"],
        },
        "variants": {
            dense_report["variant_name"]: dense_report,
            module_report["variant_name"]: module_report,
        },
        "hypothesis": {
            "description": (
                f"{module_report['variant_name']} improves {resolved_primary_metric} relative to dense_trained on "
                f"{dataset_name}:{eval_qrels_split} after qrels-supervised training."
            ),
            "module_variant": module_report["variant_name"],
            "baseline_variant": dense_report["variant_name"],
            "primary_metric": resolved_primary_metric,
            "goal": "maximize",
            "passed": improvement > 0.0,
            "improvement_summary": _summarize_numeric([improvement]),
        },
        "summary": {
            "module_primary_metric": float(module_metrics[resolved_primary_metric]),
            "baseline_primary_metric": float(baseline_metrics[resolved_primary_metric]),
            "improvement_vs_baseline": improvement,
            "train_queries": int(train_split["query_features"].shape[0]),
            "eval_queries": int(eval_split["query_features"].shape[0]),
        },
    }


def render_hf_retrieval_supervised_markdown(report: Mapping[str, Any]) -> str:
    """Render a compact Markdown summary for the supervised retrieval study."""

    hypothesis = report["hypothesis"]
    baseline_variant = hypothesis["baseline_variant"]
    module_variant = hypothesis["module_variant"]
    baseline = report["variants"][baseline_variant]
    module = report["variants"][module_variant]
    primary_metric = hypothesis["primary_metric"]

    lines = [
        "# GRAB HF Supervised Retrieval Report",
        "",
        f"Module: `{report['metadata']['module']}`",
        f"Dataset: `{report['metadata']['dataset_name']}`",
        f"Train split: `{report['metadata']['train_qrels_split']}`",
        f"Eval split: `{report['metadata']['eval_qrels_split']}`",
        f"Encoder: `{report['metadata']['encoder']}`",
        f"Candidate pool: `{report['metadata']['candidate_pool_size']}`",
        "",
        "## Hypothesis",
        "",
        f"- Description: `{hypothesis['description']}`",
        f"- Status: `{'PASS' if hypothesis['passed'] else 'FAIL'}`",
        f"- Improvement: `{report['summary']['improvement_vs_baseline']:+.4f}`",
        "",
        "## Eval Metrics",
        "",
        "| Variant | Primary metric | nDCG@10 | Recall@10 | MRR@10 | Positive mass | Eval loss |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        "| {baseline} | {primary:.4f} | {ndcg:.4f} | {recall:.4f} | {mrr:.4f} | {positive_mass:.4f} | {loss:.4f} |".format(
            baseline=baseline_variant,
            primary=baseline["eval_metrics"][primary_metric],
            ndcg=baseline["eval_metrics"].get("ndcg_at_10", 0.0),
            recall=baseline["eval_metrics"].get("recall_at_10", 0.0),
            mrr=baseline["eval_metrics"].get("mrr_at_10", 0.0),
            positive_mass=baseline["eval_summary"]["positive_mass_mean"],
            loss=baseline["eval_summary"]["loss_mean"],
        ),
        "| {module} | {primary:.4f} | {ndcg:.4f} | {recall:.4f} | {mrr:.4f} | {positive_mass:.4f} | {loss:.4f} |".format(
            module=module_variant,
            primary=module["eval_metrics"][primary_metric],
            ndcg=module["eval_metrics"].get("ndcg_at_10", 0.0),
            recall=module["eval_metrics"].get("recall_at_10", 0.0),
            mrr=module["eval_metrics"].get("mrr_at_10", 0.0),
            positive_mass=module["eval_summary"]["positive_mass_mean"],
            loss=module["eval_summary"]["loss_mean"],
        ),
        "",
        "## Training Curves",
        "",
        f"- Selection metric: `{baseline['selection_metric']}`",
        f"- Best epoch ({baseline_variant}): `{baseline['best_epoch']}`",
        f"- Best epoch ({module_variant}): `{module['best_epoch']}`",
        "",
        "| Variant | Initial train loss | Final train loss | Initial eval loss | Final eval loss |",
        "| --- | ---: | ---: | ---: | ---: |",
        "| {baseline} | {train_init:.4f} | {train_final:.4f} | {eval_init:.4f} | {eval_final:.4f} |".format(
            baseline=baseline_variant,
            train_init=baseline["history"]["train_loss"][0],
            train_final=baseline["history"]["train_loss"][-1],
            eval_init=baseline["history"]["eval_loss"][0],
            eval_final=baseline["history"]["eval_loss"][-1],
        ),
        "| {module} | {train_init:.4f} | {train_final:.4f} | {eval_init:.4f} | {eval_final:.4f} |".format(
            module=module_variant,
            train_init=module["history"]["train_loss"][0],
            train_final=module["history"]["train_loss"][-1],
            eval_init=module["history"]["eval_loss"][0],
            eval_final=module["history"]["eval_loss"][-1],
        ),
        "",
        "## Candidate Pools",
        "",
        "- Train pool diagnostics: `{}`".format(report["candidate_pool_diagnostics"]["train"]),
        "- Eval pool diagnostics: `{}`".format(report["candidate_pool_diagnostics"]["eval"]),
        "",
        "## Optimizer Diagnostics",
        "",
        f"- {baseline_variant}: `{baseline['optimizer_summary']}`",
        f"- {module_variant}: `{module['optimizer_summary']}`",
    ]
    return "\n".join(lines) + "\n"


def _train_supervised_variant(
    *,
    variant_name: str,
    model: nn.Module,
    train_split: Mapping[str, Tensor | dict[str, float]],
    eval_split: Mapping[str, Tensor | dict[str, float]],
    corpus_ids: Sequence[str],
    qrels_eval: Mapping[str, Mapping[str, float]],
    metrics_ks: Sequence[int],
    learning_rate: float,
    weight_decay: float,
    grad_clip_max_norm: float,
    train_epochs: int,
    batch_size: int,
    aux_loss_weight: float,
    seed: int,
    is_grab_variant: bool,
    selection_metric: str,
) -> dict[str, Any]:
    """Train one retrieval variant and return history, metrics, and optimizer summaries."""

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    permutation_generator = torch.Generator(device=train_split["query_features"].device).manual_seed(seed)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_positive_mass": [],
        "eval_loss": [],
        "eval_positive_mass": [],
        "eval_ndcg_at_10": [],
        "eval_selection_metric": [],
    }
    optimizer_history: dict[str, list[float]] = {}

    initial_eval = _evaluate_supervised_variant(
        model=model,
        split=eval_split,
        corpus_ids=corpus_ids,
        qrels=qrels_eval,
        metrics_ks=metrics_ks,
        is_grab_variant=is_grab_variant,
        aux_loss_weight=aux_loss_weight,
        batch_size=batch_size,
    )
    initial_train = _evaluate_supervised_variant(
        model=model,
        split=train_split,
        corpus_ids=corpus_ids,
        qrels=None,
        metrics_ks=metrics_ks,
        is_grab_variant=is_grab_variant,
        aux_loss_weight=aux_loss_weight,
        batch_size=batch_size,
    )
    history["train_loss"].append(initial_train["summary"]["loss_mean"])
    history["train_positive_mass"].append(initial_train["summary"]["positive_mass_mean"])
    history["eval_loss"].append(initial_eval["summary"]["loss_mean"])
    history["eval_positive_mass"].append(initial_eval["summary"]["positive_mass_mean"])
    history["eval_ndcg_at_10"].append(initial_eval["metrics"].get("ndcg_at_10", 0.0))
    history["eval_selection_metric"].append(initial_eval["metrics"].get(selection_metric, float("-inf")))

    best_metric = float(initial_eval["metrics"].get(selection_metric, float("-inf")))
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    num_queries = int(train_split["query_features"].shape[0])
    for epoch in range(1, train_epochs + 1):
        query_order = torch.randperm(num_queries, generator=permutation_generator, device=train_split["query_features"].device)
        model.train()
        for start in range(0, num_queries, batch_size):
            batch_indices = query_order[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            parameter_snapshots = _clone_trainable_parameters(model)
            loss, _, _ = _supervised_batch_loss(
                model=model,
                query_features=train_split["query_features"][batch_indices],
                candidate_indices=train_split["candidate_indices"][batch_indices],
                corpus_features=train_split["corpus_features"],
                target_weights=train_split["target_weights"][batch_indices],
                valid_targets=train_split["valid_targets"][batch_indices],
                aux_loss_weight=aux_loss_weight,
                is_grab_variant=is_grab_variant,
            )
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
            _append_scalar_history(optimizer_history, optimizer_metrics)

        eval_report = _evaluate_supervised_variant(
            model=model,
            split=eval_split,
            corpus_ids=corpus_ids,
            qrels=qrels_eval,
            metrics_ks=metrics_ks,
            is_grab_variant=is_grab_variant,
            aux_loss_weight=aux_loss_weight,
            batch_size=batch_size,
        )
        train_report = _evaluate_supervised_variant(
            model=model,
            split=train_split,
            corpus_ids=corpus_ids,
            qrels=None,
            metrics_ks=metrics_ks,
            is_grab_variant=is_grab_variant,
            aux_loss_weight=aux_loss_weight,
            batch_size=batch_size,
        )
        history["train_loss"].append(train_report["summary"]["loss_mean"])
        history["train_positive_mass"].append(train_report["summary"]["positive_mass_mean"])
        history["eval_loss"].append(eval_report["summary"]["loss_mean"])
        history["eval_positive_mass"].append(eval_report["summary"]["positive_mass_mean"])
        history["eval_ndcg_at_10"].append(eval_report["metrics"].get("ndcg_at_10", 0.0))
        current_metric = float(eval_report["metrics"].get(selection_metric, float("-inf")))
        history["eval_selection_metric"].append(current_metric)
        if current_metric > best_metric:
            best_metric = current_metric
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)

    final_eval = _evaluate_supervised_variant(
        model=model,
        split=eval_split,
        corpus_ids=corpus_ids,
        qrels=qrels_eval,
        metrics_ks=metrics_ks,
        is_grab_variant=is_grab_variant,
        aux_loss_weight=aux_loss_weight,
        batch_size=batch_size,
    )
    final_train = _evaluate_supervised_variant(
        model=model,
        split=train_split,
        corpus_ids=corpus_ids,
        qrels=None,
        metrics_ks=metrics_ks,
        is_grab_variant=is_grab_variant,
        aux_loss_weight=aux_loss_weight,
        batch_size=batch_size,
    )

    return {
        "variant_name": variant_name,
        "history": history,
        "initial_eval_summary": initial_eval["summary"],
        "initial_train_summary": initial_train["summary"],
        "eval_summary": final_eval["summary"],
        "train_summary": final_train["summary"],
        "eval_metrics": final_eval["metrics"],
        "optimizer_summary": _summarize_optimizer_history(optimizer_history),
        "selection_metric": selection_metric,
        "best_epoch": int(best_epoch),
        "best_selection_metric": float(best_metric),
    }


def _evaluate_supervised_variant(
    *,
    model: nn.Module,
    split: Mapping[str, Tensor | dict[str, float]],
    corpus_ids: Sequence[str],
    qrels: Mapping[str, Mapping[str, float]] | None,
    metrics_ks: Sequence[int],
    is_grab_variant: bool,
    aux_loss_weight: float,
    batch_size: int,
) -> dict[str, Any]:
    """Evaluate one trained variant on a prepared candidate-pool split."""

    model.eval()
    rankings: dict[str, list[str]] = {}
    totals = {
        "loss_total": 0.0,
        "primary_loss_total": 0.0,
        "aux_loss_total": 0.0,
        "positive_mass_total": 0.0,
        "valid_query_count": 0.0,
        "query_count": 0.0,
        "positive_query_total": 0.0,
    }
    metric_totals: dict[str, float] = {}
    with torch.inference_mode():
        num_queries = int(split["query_features"].shape[0])
        for start in range(0, num_queries, batch_size):
            end = min(start + batch_size, num_queries)
            _, summary, payload = _supervised_batch_loss(
                model=model,
                query_features=split["query_features"][start:end],
                candidate_indices=split["candidate_indices"][start:end],
                corpus_features=split["corpus_features"],
                target_weights=split["target_weights"][start:end],
                valid_targets=split["valid_targets"][start:end],
                aux_loss_weight=aux_loss_weight,
                is_grab_variant=is_grab_variant,
            )
            for name in ("loss_total", "primary_loss_total", "aux_loss_total", "positive_mass_total", "valid_query_count", "query_count", "positive_query_total"):
                totals[name] += float(summary[name])
            for name, value in summary.items():
                if not name.endswith("_mean") or name in {"loss_mean", "primary_loss_mean", "aux_loss_mean", "positive_mass_mean"}:
                    continue
                metric_totals[name] = metric_totals.get(name, 0.0) + (float(value) * float(summary["query_count"]))
            if qrels is not None:
                rankings.update(
                    _rankings_from_candidate_scores(
                        candidate_indices=split["candidate_indices"][start:end],
                        scores=payload["scores"],
                        corpus_ids=corpus_ids,
                        query_ids=split["query_ids"][start:end],
                        top_k=max(metrics_ks),
                    )
                )
        metrics = _summarize_rankings(rankings, qrels, ks=metrics_ks) if qrels is not None else {}
    valid_count = max(totals["valid_query_count"], 1.0)
    query_count = max(totals["query_count"], 1.0)
    summary = {
        "loss_mean": totals["loss_total"] / valid_count,
        "primary_loss_mean": totals["primary_loss_total"] / valid_count,
        "aux_loss_mean": totals["aux_loss_total"] / valid_count if is_grab_variant else 0.0,
        "positive_mass_mean": totals["positive_mass_total"] / valid_count,
        "positive_query_fraction": totals["positive_query_total"] / query_count,
    }
    for name, total in metric_totals.items():
        summary[name] = total / query_count
    return {
        "loss": float(summary["loss_mean"]),
        "summary": summary,
        "metrics": metrics,
    }


def _supervised_batch_loss(
    *,
    model: nn.Module,
    query_features: Tensor,
    candidate_indices: Tensor,
    corpus_features: Tensor,
    target_weights: Tensor,
    valid_targets: Tensor,
    aux_loss_weight: float,
    is_grab_variant: bool,
) -> tuple[Tensor, dict[str, float], dict[str, Tensor]]:
    """Compute listwise loss and compact diagnostics for one query batch."""

    candidate_memory = corpus_features[candidate_indices]
    scores, metrics = model(query_features, candidate_memory)
    log_probs = torch.log_softmax(scores, dim=-1)
    primary_loss = -(target_weights * log_probs).sum(dim=-1)
    valid_count = valid_targets.to(dtype=scores.dtype).sum().clamp_min(1.0)
    loss = (primary_loss * valid_targets.to(dtype=scores.dtype)).sum() / valid_count

    aux_loss = torch.zeros((), device=scores.device, dtype=scores.dtype)
    if is_grab_variant and aux_loss_weight > 0.0 and "coeffs" in metrics:
        coeff_log_probs = torch.log(metrics["coeffs"].clamp_min(1e-8))
        coeff_loss = -(target_weights * coeff_log_probs).sum(dim=-1)
        aux_loss = (coeff_loss * valid_targets.to(dtype=scores.dtype)).sum() / valid_count
        loss = loss + (aux_loss_weight * aux_loss)

    positive_mask = target_weights > 0.0
    positive_mass = (torch.softmax(scores, dim=-1) * positive_mask.to(dtype=scores.dtype)).sum(dim=-1)
    summary = {
        "loss_mean": float(loss.item()),
        "primary_loss_mean": float(((primary_loss * valid_targets.to(dtype=scores.dtype)).sum() / valid_count).item()),
        "aux_loss_mean": float(aux_loss.item()) if is_grab_variant else 0.0,
        "positive_mass_mean": float(
            (positive_mass * valid_targets.to(dtype=scores.dtype)).sum().item() / float(valid_count.item())
        ),
        "positive_query_fraction": float(valid_targets.to(dtype=scores.dtype).mean().item()),
        "loss_total": float((loss.detach() * valid_count).item()),
        "primary_loss_total": float((primary_loss * valid_targets.to(dtype=scores.dtype)).sum().item()),
        "aux_loss_total": float((aux_loss.detach() * valid_count).item()) if is_grab_variant else 0.0,
        "positive_mass_total": float((positive_mass * valid_targets.to(dtype=scores.dtype)).sum().item()),
        "valid_query_count": float(valid_count.item()),
        "query_count": float(query_features.shape[0]),
        "positive_query_total": float(valid_targets.to(dtype=scores.dtype).sum().item()),
    }
    summary.update(_extract_metric_means(metrics))
    return loss, summary, {"scores": scores}


def _prepare_supervised_split(
    *,
    split_name: str,
    corpus_ids: Sequence[str],
    corpus_id_to_index: Mapping[str, int],
    query_ids: Sequence[str],
    qrels: Mapping[str, Mapping[str, float]],
    query_features: Tensor,
    corpus_features: Tensor,
    candidate_pool_size: int,
    inject_positives: bool,
    max_dense_score_elements: int,
    device: torch.device,
) -> dict[str, Tensor | list[str] | dict[str, float]]:
    """Build static candidate pools and target distributions for one retrieval split."""

    _, candidate_indices = _dense_topk_search(
        query_features,
        corpus_features,
        top_k=candidate_pool_size,
        max_elements=max_dense_score_elements,
    )
    if inject_positives:
        candidate_indices = _inject_positive_documents(
            candidate_indices=candidate_indices,
            corpus_id_to_index=corpus_id_to_index,
            query_ids=query_ids,
            qrels=qrels,
        )

    target_weights, valid_targets = _build_target_weights(
        candidate_indices=candidate_indices,
        corpus_ids=corpus_ids,
        query_ids=query_ids,
        qrels=qrels,
        device=device,
    )
    pool_diagnostics = _candidate_pool_diagnostics(
        candidate_indices,
        corpus_ids=corpus_ids,
        query_ids=query_ids,
        qrels=qrels,
    )
    return {
        "split_name": split_name,
        "query_ids": list(query_ids),
        "query_features": query_features,
        "corpus_features": corpus_features,
        "candidate_indices": candidate_indices.to(device=device),
        "target_weights": target_weights.to(device=device),
        "valid_targets": valid_targets.to(device=device),
        "pool_diagnostics": pool_diagnostics,
    }


def _inject_positive_documents(
    *,
    candidate_indices: Tensor,
    corpus_id_to_index: Mapping[str, int],
    query_ids: Sequence[str],
    qrels: Mapping[str, Mapping[str, float]],
) -> Tensor:
    """Inject missing positive documents into training candidate pools."""

    updated = candidate_indices.clone()
    for row_index, query_id in enumerate(query_ids):
        positives = [
            corpus_id_to_index[doc_id]
            for doc_id, score in qrels.get(query_id, {}).items()
            if score > 0.0 and doc_id in corpus_id_to_index
        ]
        if not positives:
            continue
        current = updated[row_index].tolist()
        seen = set(current)
        replace_from = len(current) - 1
        for positive_index in positives:
            if positive_index in seen or replace_from < 0:
                continue
            current[replace_from] = positive_index
            seen.add(positive_index)
            replace_from -= 1
        updated[row_index] = torch.as_tensor(current, dtype=updated.dtype, device=updated.device)
    return updated


def _build_target_weights(
    *,
    candidate_indices: Tensor,
    corpus_ids: Sequence[str],
    query_ids: Sequence[str],
    qrels: Mapping[str, Mapping[str, float]],
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Build normalized target weights over the candidate pool."""

    weights = torch.zeros(candidate_indices.shape, dtype=torch.float32, device=device)
    valid_targets = torch.zeros(candidate_indices.shape[0], dtype=torch.bool, device=device)
    for row_index, query_id in enumerate(query_ids):
        relevant = qrels.get(query_id, {})
        row_values = [float(relevant.get(corpus_ids[int(index)], 0.0)) for index in candidate_indices[row_index].tolist()]
        row_tensor = torch.as_tensor(row_values, dtype=torch.float32, device=device)
        positive_sum = row_tensor.sum()
        if positive_sum > 0.0:
            row_tensor = row_tensor / positive_sum
            valid_targets[row_index] = True
        weights[row_index] = row_tensor
    return weights, valid_targets


def _rankings_from_candidate_scores(
    *,
    candidate_indices: Tensor,
    scores: Tensor,
    corpus_ids: Sequence[str],
    query_ids: Sequence[str],
    top_k: int,
) -> dict[str, list[str]]:
    """Convert candidate-pool scores into ranked corpus-id lists."""

    ranked_positions = torch.argsort(scores, dim=-1, descending=True)[:, :top_k]
    ranked_indices = candidate_indices.gather(dim=-1, index=ranked_positions)
    return _rankings_from_indices(corpus_ids, ranked_indices, query_ids=query_ids)


def _build_supervised_module(
    module_name: str,
    *,
    input_dim: int,
    hidden_dim: int,
    config: GRABConfig,
    mark_signal_mode: str,
    hybrid_score_blend_init: float,
) -> nn.Module:
    """Instantiate the requested supervised GRAB reranker."""

    if module_name == "hs":
        return _HSRetrievalReranker(input_dim=input_dim, hidden_dim=hidden_dim, config=config)
    return _HybridRetrievalReranker(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        config=config,
        mark_signal_mode=mark_signal_mode,
        score_blend_init=hybrid_score_blend_init,
    )


def _default_supervised_retrieval_config(module_name: str, *, hidden_dim: int, num_memories: int) -> GRABConfig:
    """Build conservative qrels-supervised retrieval defaults."""

    if module_name == "hs":
        return GRABConfig(
            hidden_dim=hidden_dim,
            num_memories=num_memories,
            num_steps=1,
            beta=4.0,
            gate_init=0.05,
            learnable_gate=True,
            top_k=min(32, num_memories),
            anchor_mode="sequence_mean",
            metrics_top_k=min(10, num_memories),
        )
    return GRABConfig(
        hidden_dim=hidden_dim,
        num_memories=num_memories,
        num_steps=1,
        beta=4.0,
        eta=0.25,
        lambda_base=1.0,
        tau=0.0,
        gate_init=0.05,
        learnable_gate=True,
        temperature=0.9,
        top_k=min(32, num_memories),
        anchor_mode="sequence_mean",
        metrics_top_k=min(10, num_memories),
    )


def _resolve_primary_metric(primary_metric: str, *, metrics_ks: Sequence[int]) -> str:
    """Resolve the requested primary metric against the available retrieval cutoffs."""

    if primary_metric != "ndcg_at_10":
        return primary_metric
    if 10 in metrics_ks:
        return primary_metric
    return f"ndcg_at_{max(metrics_ks)}"


def _resolve_aux_loss_weight(module_name: str, aux_loss_weight: float | None) -> float:
    """Resolve module-specific auxiliary-loss defaults for supervised retrieval."""

    if aux_loss_weight is not None:
        return float(aux_loss_weight)
    return 0.25 if module_name == "hybrid" else 0.0


def _logit_from_probability(value: float, *, eps: float = 1e-6) -> float:
    """Convert a probability into a finite logit for scalar parameter initialization."""

    clipped = min(max(value, eps), 1.0 - eps)
    return math.log(clipped / (1.0 - clipped))


def _adapt_supervised_retrieval_config(config: GRABConfig, *, hidden_dim: int, num_memories: int) -> GRABConfig:
    """Adapt a config so it matches the encoded retrieval shapes."""

    data = config.to_dict()
    data["hidden_dim"] = hidden_dim
    data["num_memories"] = num_memories
    data["metrics_top_k"] = min(int(data.get("metrics_top_k", 1)), num_memories)
    if data.get("top_k") is not None:
        data["top_k"] = min(int(data["top_k"]), num_memories)
    return GRABConfig.from_dict(data)


def _build_mark_signal(base_logits: Tensor, *, mode: str) -> Tensor:
    """Build a mark signal from similarity-derived logits."""

    if mode == "similarity":
        return base_logits.clone()
    if mode == "centered_similarity":
        return base_logits - base_logits.mean(dim=-1, keepdim=True)
    top_indices = base_logits.argmax(dim=-1, keepdim=True)
    mark_signal = torch.full_like(base_logits, -1.0)
    return mark_signal.scatter(dim=-1, index=top_indices, value=1.0)


def _extract_metric_means(metrics: Mapping[str, Tensor]) -> dict[str, float]:
    """Pull a compact set of scalar means out of a metrics mapping."""

    extracted: dict[str, float] = {}
    for name in (
        "coeff_entropy",
        "gate_alpha",
        "cosine_delta",
        "retrieval_norm",
        "hybrid_retrieval_norm",
        "cs_coeff_entropy",
        "hs_cosine_delta",
        "score_blend_alpha",
    ):
        value = metrics.get(name)
        if value is None:
            continue
        tensor = torch.as_tensor(value, dtype=torch.float32)
        if tensor.numel() == 0:
            continue
        extracted[f"{name}_mean"] = float(tensor.mean().item())
    return extracted


def _append_scalar_history(history: dict[str, list[float]], metrics: Mapping[str, float]) -> None:
    """Append scalar metrics into a mutable history dictionary."""

    for name, value in metrics.items():
        history.setdefault(name, []).append(float(value))


def _initialize_projection(layer: nn.Linear) -> None:
    """Initialize projection layers conservatively for retrieval finetuning."""

    nn.init.zeros_(layer.bias)
    if layer.weight.shape[0] == layer.weight.shape[1]:
        nn.init.eye_(layer.weight)
    else:
        nn.init.xavier_uniform_(layer.weight)


__all__ = [
    "render_hf_retrieval_supervised_markdown",
    "run_hf_retrieval_supervised_study",
]
