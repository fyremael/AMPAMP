from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch import Tensor

from .config import GRABConfig
from .cs_grab import CSGRAB
from .hf_text import encode_texts
from .householder import l2_normalize
from .hs_grab import HSGRAB
from .hybrid import HybridGRAB
from .runner import load_grab_config_file

try:
    from datasets import load_dataset
except ImportError:  # pragma: no cover - exercised when datasets support is unavailable.
    load_dataset = None


_HF_RETRIEVAL_MODULES = {"hs", "cs", "hybrid"}
_HF_ENCODERS = {"hash", "transformer"}
_HF_MARK_SIGNAL_MODES = {"similarity", "centered_similarity", "self_top1"}
_DEFAULT_RETRIEVAL_PRIMARY_METRIC = "ndcg_at_10"
_DEFAULT_RETRIEVAL_BASELINE = "dense_retrieval"
_DEFAULT_RETRIEVAL_GOAL = "maximize"


def load_hf_retrieval_data(
    dataset_name: str,
    *,
    qrels_split: str = "test",
    max_query_examples: int | None = None,
    max_corpus_examples: int | None = None,
    corpus_text_columns: Sequence[str] = ("title", "text"),
    query_text_column: str = "text",
    seed: int = 7,
) -> dict[str, Any]:
    """Load an MTEB/BEIR-style retrieval dataset into plain Python records."""

    if load_dataset is None:
        raise ImportError(
            "Hugging Face retrieval loading requires the `datasets` package. Install `grab[hf]` or install datasets directly."
        )
    if not dataset_name:
        raise ValueError("dataset_name must be a non-empty string.")
    if not qrels_split:
        raise ValueError("qrels_split must be a non-empty string.")
    if max_query_examples is not None and max_query_examples <= 0:
        raise ValueError("max_query_examples must be positive when provided.")
    if max_corpus_examples is not None and max_corpus_examples <= 0:
        raise ValueError("max_corpus_examples must be positive when provided.")

    corpus_dataset = load_dataset(dataset_name, "corpus", split="corpus")
    queries_dataset = load_dataset(dataset_name, "queries", split="queries")
    qrels_dataset = load_dataset(dataset_name, split=qrels_split)

    corpus_records = _extract_corpus_records(corpus_dataset, text_columns=corpus_text_columns)
    query_records = _extract_query_records(queries_dataset, text_column=query_text_column)
    qrels_records = _extract_qrels_records(qrels_dataset)
    qrels_records, query_records = _filter_qrels_to_available_corpus(
        qrels_records,
        query_records,
        corpus_ids=set(corpus_records),
    )

    selected_query_ids = sorted(qrels_records)
    if max_query_examples is not None and len(selected_query_ids) > max_query_examples:
        generator = random.Random(seed)
        selected_query_ids = sorted(generator.sample(selected_query_ids, k=max_query_examples))

    qrels_records = {query_id: qrels_records[query_id] for query_id in selected_query_ids}
    query_records = {query_id: query_records[query_id] for query_id in selected_query_ids if query_id in query_records}
    missing_queries = sorted(set(selected_query_ids) - set(query_records))
    if missing_queries:
        preview = missing_queries[:5]
        raise ValueError(
            "The selected qrels reference query ids that are missing from the query split. "
            f"Missing ids include {preview}."
        )

    selected_corpus_ids = set(corpus_records)
    if max_corpus_examples is not None and len(corpus_records) > max_corpus_examples:
        relevant_corpus_ids = {
            corpus_id
            for query_qrels in qrels_records.values()
            for corpus_id, score in query_qrels.items()
            if score > 0.0
        }
        if len(relevant_corpus_ids) > max_corpus_examples:
            raise ValueError(
                "max_corpus_examples is too small to include every relevant document for the selected queries. "
                f"Need at least {len(relevant_corpus_ids)} examples but received {max_corpus_examples}."
            )

        remaining_ids = sorted(set(corpus_records) - relevant_corpus_ids)
        generator = random.Random(seed + 1)
        num_extra = max_corpus_examples - len(relevant_corpus_ids)
        sampled_ids = generator.sample(remaining_ids, k=num_extra) if num_extra < len(remaining_ids) else remaining_ids
        selected_corpus_ids = relevant_corpus_ids | set(sampled_ids)

    corpus_records = {
        corpus_id: corpus_records[corpus_id]
        for corpus_id in sorted(selected_corpus_ids)
    }

    return {
        "dataset_name": dataset_name,
        "qrels_split": qrels_split,
        "corpus": corpus_records,
        "queries": query_records,
        "qrels": qrels_records,
    }


def run_hf_retrieval_hypothesis(
    *,
    module_name: str,
    dataset_name: str = "mteb/scifact",
    config_path: str | Path | None = None,
    qrels_splits: Sequence[str] = ("test",),
    max_query_examples: int | None = None,
    max_corpus_examples: int | None = None,
    encoder: str = "hash",
    feature_dim: int = 256,
    batch_size: int = 128,
    lowercase: bool = True,
    transformer_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    max_length: int = 256,
    device: str | None = None,
    candidate_pool_size: int = 64,
    metrics_ks: Sequence[int] = (1, 3, 5, 10),
    primary_metric: str = _DEFAULT_RETRIEVAL_PRIMARY_METRIC,
    baseline_variant: str = _DEFAULT_RETRIEVAL_BASELINE,
    goal: str = _DEFAULT_RETRIEVAL_GOAL,
    mark_signal_mode: str = "similarity",
    max_dense_score_elements: int = 25_000_000,
    seed: int = 7,
) -> dict[str, Any]:
    """Run a torch-first retrieval hypothesis study on an MTEB/BEIR-style dataset."""

    module_name = module_name.lower()
    if module_name not in _HF_RETRIEVAL_MODULES:
        raise ValueError(f"module_name must be one of {sorted(_HF_RETRIEVAL_MODULES)}.")
    if encoder.lower() not in _HF_ENCODERS:
        raise ValueError(f"encoder must be one of {sorted(_HF_ENCODERS)}.")
    if mark_signal_mode.lower() not in _HF_MARK_SIGNAL_MODES:
        raise ValueError(f"mark_signal_mode must be one of {sorted(_HF_MARK_SIGNAL_MODES)}.")
    if not qrels_splits:
        raise ValueError("qrels_splits must contain at least one split name.")
    metrics_ks = tuple(sorted({int(value) for value in metrics_ks}))
    if not metrics_ks or metrics_ks[0] <= 0:
        raise ValueError("metrics_ks must contain positive integers.")
    if candidate_pool_size < metrics_ks[-1]:
        raise ValueError(
            f"candidate_pool_size={candidate_pool_size} must be at least max(metrics_ks)={metrics_ks[-1]}."
        )

    configured = load_grab_config_file(config_path) if config_path is not None else None
    case_reports = []
    resolved_config: GRABConfig | None = None
    resolved_feature_dim = feature_dim

    for offset, qrels_split in enumerate(qrels_splits):
        dataset_bundle = load_hf_retrieval_data(
            dataset_name,
            qrels_split=qrels_split,
            max_query_examples=max_query_examples,
            max_corpus_examples=max_corpus_examples,
            seed=seed + offset,
        )

        corpus_ids = list(dataset_bundle["corpus"])
        query_ids = list(dataset_bundle["queries"])
        corpus_texts = [dataset_bundle["corpus"][corpus_id] for corpus_id in corpus_ids]
        query_texts = [dataset_bundle["queries"][query_id] for query_id in query_ids]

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
        query_features = encode_texts(
            query_texts,
            encoder=encoder,
            feature_dim=feature_dim,
            batch_size=batch_size,
            lowercase=lowercase,
            transformer_model_name=transformer_model_name,
            max_length=max_length,
            device=device,
        )

        resolved_feature_dim = int(query_features.shape[-1])
        if resolved_config is None:
            if configured is None:
                resolved_config = _default_retrieval_config(
                    module_name,
                    hidden_dim=resolved_feature_dim,
                    num_memories=candidate_pool_size,
                )
            else:
                resolved_config = _adapt_config_for_retrieval(
                    configured,
                    hidden_dim=resolved_feature_dim,
                    num_memories=candidate_pool_size,
                )

        case_reports.append(
            _evaluate_retrieval_case(
                module_name,
                resolved_config,
                dataset_bundle=dataset_bundle,
                corpus_ids=corpus_ids,
                query_ids=query_ids,
                corpus_features=corpus_features,
                query_features=query_features,
                candidate_pool_size=candidate_pool_size,
                metrics_ks=metrics_ks,
                batch_size=batch_size,
                mark_signal_mode=mark_signal_mode,
                max_dense_score_elements=max_dense_score_elements,
                encoder=encoder,
            )
        )

    assert resolved_config is not None
    return _finalize_retrieval_report(
        module_name,
        resolved_config,
        case_reports,
        dataset_name=dataset_name,
        qrels_splits=qrels_splits,
        encoder=encoder,
        feature_dim=resolved_feature_dim,
        candidate_pool_size=candidate_pool_size,
        metrics_ks=metrics_ks,
        primary_metric=primary_metric,
        baseline_variant=baseline_variant,
        goal=goal,
    )


def render_hf_retrieval_hypothesis_markdown(report: Mapping[str, Any]) -> str:
    """Render a compact Markdown report for an HF retrieval hypothesis study."""

    hypothesis = report["hypothesis"]
    lines = [
        "# GRAB HF Retrieval Report",
        "",
        f"Module: `{report['metadata']['module']}`",
        f"Dataset: `{report['metadata']['dataset_name']}`",
        f"Encoder: `{report['metadata']['encoder']}`",
        f"Candidate pool: `{report['metadata']['candidate_pool_size']}`",
        "",
        "## Hypothesis",
        "",
        f"- Description: `{hypothesis['description']}`",
        f"- Status: `{'PASS' if hypothesis['passed'] else 'FAIL'}`",
        f"- Improvement summary: `mean {hypothesis['improvement_summary']['mean']:.4f}, min {hypothesis['improvement_summary']['min']:.4f}, max {hypothesis['improvement_summary']['max']:.4f}`",
        "",
        "## Case Results",
        "",
        "| Split | Module value | Baseline value | Improvement | Pool hit rate | Status |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for case in report["cases"]:
        lines.append(
            "| {name} | {module_value:.4f} | {baseline_value:.4f} | {improvement:.4f} | {pool_hit_rate:.4f} | {status} |".format(
                name=case["name"],
                module_value=case["primary_metric_value"],
                baseline_value=case["baseline_metric_value"],
                improvement=case["improvement_vs_baseline"],
                pool_hit_rate=case["module_summary"]["candidate_pool_hit_rate"],
                status="PASS" if case["passed_case"] else "FAIL",
            )
        )

    lines.extend(
        [
            "",
            "## Variant Aggregates",
            "",
            "| Variant | Primary metric | nDCG@10 | Recall@10 | MRR@10 | Pool hit rate | Pool recall |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    primary_metric = hypothesis["primary_metric"]
    for variant_name, metrics in report["aggregates"].items():
        lines.append(
            "| {name} | {primary} | {ndcg} | {recall} | {mrr} | {pool_hit_rate} | {pool_recall} |".format(
                name=variant_name,
                primary=_format_summary(metrics.get(primary_metric)),
                ndcg=_format_summary(metrics.get("ndcg_at_10")),
                recall=_format_summary(metrics.get("recall_at_10")),
                mrr=_format_summary(metrics.get("mrr_at_10")),
                pool_hit_rate=_format_summary(metrics.get("candidate_pool_hit_rate")),
                pool_recall=_format_summary(metrics.get("candidate_pool_recall_mean")),
            )
        )

    lines.extend(
        [
            "",
            "## Diagnostics",
            "",
        ]
    )
    for variant_name, diagnostics in report["diagnostics"].items():
        lines.append(f"- {variant_name}: `{diagnostics}`")
    return "\n".join(lines) + "\n"


def _evaluate_retrieval_case(
    module_name: str,
    config: GRABConfig,
    *,
    dataset_bundle: Mapping[str, Any],
    corpus_ids: list[str],
    query_ids: list[str],
    corpus_features: Tensor,
    query_features: Tensor,
    candidate_pool_size: int,
    metrics_ks: Sequence[int],
    batch_size: int,
    mark_signal_mode: str,
    max_dense_score_elements: int,
    encoder: str,
) -> dict[str, Any]:
    """Evaluate one retrieval split against a dense baseline."""

    dense_topk_scores, dense_topk_indices = _dense_topk_search(
        query_features,
        corpus_features,
        top_k=candidate_pool_size,
        max_elements=max_dense_score_elements,
    )
    candidate_pool_size = min(candidate_pool_size, dense_topk_indices.shape[-1])
    candidate_indices = dense_topk_indices[:, :candidate_pool_size]
    candidate_scores = dense_topk_scores[:, :candidate_pool_size]

    qrels = dataset_bundle["qrels"]
    baseline_rankings = _rankings_from_indices(
        corpus_ids,
        candidate_indices[:, : metrics_ks[-1]],
        query_ids=query_ids,
    )
    baseline_metrics = _summarize_rankings(
        baseline_rankings,
        qrels,
        ks=metrics_ks,
    )
    pool_diagnostics = _candidate_pool_diagnostics(
        candidate_indices,
        corpus_ids=corpus_ids,
        query_ids=query_ids,
        qrels=qrels,
    )
    baseline_metrics.update(pool_diagnostics)

    model = _build_retrieval_model(module_name, config)
    module_rankings: dict[str, list[str]] = {}
    diagnostic_buckets: dict[str, list[float]] = {}

    with torch.inference_mode():
        for start in range(0, len(query_ids), batch_size):
            end = min(start + batch_size, len(query_ids))
            batch_queries = query_features[start:end]
            batch_candidate_indices = candidate_indices[start:end]
            batch_memory = corpus_features[batch_candidate_indices]
            batch_base_logits = candidate_scores[start:end]

            if module_name == "hs":
                hidden, metrics = model(batch_queries, batch_memory)
                rerank_scores = torch.einsum(
                    "bd,bkd->bk",
                    l2_normalize(hidden, eps=config.eps),
                    l2_normalize(batch_memory, eps=config.eps),
                )
            elif module_name == "cs":
                mark_signal = _build_mark_signal(batch_base_logits, mode=mark_signal_mode)
                coeffs, logits, metrics = model(batch_base_logits, mark_signal)
                rerank_scores = coeffs
            else:
                mark_signal = _build_mark_signal(batch_base_logits, mode=mark_signal_mode)
                hidden, coeffs, logits, metrics = model(
                    batch_queries,
                    batch_memory,
                    batch_base_logits,
                    mark_signal,
                )
                rerank_scores = torch.einsum(
                    "bd,bkd->bk",
                    l2_normalize(hidden, eps=config.eps),
                    l2_normalize(batch_memory, eps=config.eps),
                )

            batch_ranked_positions = torch.argsort(rerank_scores, dim=-1, descending=True)[:, : metrics_ks[-1]]
            batch_ranked_indices = batch_candidate_indices.gather(dim=-1, index=batch_ranked_positions)
            module_rankings.update(
                _rankings_from_indices(
                    corpus_ids,
                    batch_ranked_indices,
                    query_ids=query_ids[start:end],
                )
            )
            _accumulate_diagnostics(diagnostic_buckets, module_name, metrics)

    module_metrics = _summarize_rankings(module_rankings, qrels, ks=metrics_ks)
    module_metrics.update(pool_diagnostics)

    return {
        "name": str(dataset_bundle["qrels_split"]),
        "input_metadata": {
            "source": "huggingface_retrieval",
            "dataset_name": str(dataset_bundle["dataset_name"]),
            "qrels_split": str(dataset_bundle["qrels_split"]),
            "encoder": encoder,
            "num_queries": len(query_ids),
            "num_corpus": len(corpus_ids),
        },
        "module_summary": module_metrics,
        "baselines": {"dense_retrieval": baseline_metrics},
        "diagnostics": {
            "dense_retrieval": pool_diagnostics,
            _module_variant_name(module_name): _finalize_diagnostics(diagnostic_buckets),
        },
    }


def _finalize_retrieval_report(
    module_name: str,
    config: GRABConfig,
    case_reports: list[dict[str, Any]],
    *,
    dataset_name: str,
    qrels_splits: Sequence[str],
    encoder: str,
    feature_dim: int,
    candidate_pool_size: int,
    metrics_ks: Sequence[int],
    primary_metric: str,
    baseline_variant: str,
    goal: str,
) -> dict[str, Any]:
    """Finalize retrieval case reports into one machine-readable study report."""

    if not case_reports:
        raise ValueError("case_reports must contain at least one evaluated split.")
    resolved_primary_metric = _resolve_primary_metric(primary_metric, metrics_ks=metrics_ks)
    if baseline_variant != _DEFAULT_RETRIEVAL_BASELINE:
        raise ValueError(
            f"baseline_variant must be {_DEFAULT_RETRIEVAL_BASELINE!r} for retrieval studies; received {baseline_variant!r}."
        )
    if goal != _DEFAULT_RETRIEVAL_GOAL:
        raise ValueError(
            f"goal must be {_DEFAULT_RETRIEVAL_GOAL!r} for retrieval studies; received {goal!r}."
        )
    for case in case_reports:
        if resolved_primary_metric not in case["module_summary"]:
            raise ValueError(
                f"primary_metric {resolved_primary_metric!r} is unavailable in the module summary for split {case['name']}."
            )
        if resolved_primary_metric not in case["baselines"][baseline_variant]:
            raise ValueError(
                f"primary_metric {resolved_primary_metric!r} is unavailable for baseline {baseline_variant!r} in split {case['name']}."
            )

    for case in case_reports:
        module_value = float(case["module_summary"][resolved_primary_metric])
        baseline_value = float(case["baselines"][baseline_variant][resolved_primary_metric])
        case["primary_metric_value"] = module_value
        case["baseline_metric_value"] = baseline_value
        case["improvement_vs_baseline"] = module_value - baseline_value
        case["passed_case"] = case["improvement_vs_baseline"] > 0.0

    module_variant = _module_variant_name(module_name)
    improvement_summary = _summarize_numeric(case["improvement_vs_baseline"] for case in case_reports)
    aggregates = _aggregate_variant_metrics(case_reports, module_variant=module_variant)
    diagnostics = _aggregate_diagnostics(case_reports, module_variant=module_variant)

    return {
        "metadata": {
            "backend": "torch",
            "study": "hf_retrieval_hypothesis",
            "module": module_name,
            "dataset_name": dataset_name,
            "qrels_splits": list(qrels_splits),
            "encoder": encoder,
            "feature_dim": feature_dim,
            "candidate_pool_size": candidate_pool_size,
            "metrics_ks": list(metrics_ks),
            "num_cases": len(case_reports),
        },
        "config": config.to_dict(),
        "hypothesis": {
            "description": (
                f"{module_variant} improves {resolved_primary_metric} relative to {baseline_variant} on the provided retrieval splits."
            ),
            "module_variant": module_variant,
            "baseline_variant": baseline_variant,
            "primary_metric": resolved_primary_metric,
            "goal": goal,
            "passed": improvement_summary["min"] > 0.0,
            "improvement_summary": improvement_summary,
        },
        "cases": case_reports,
        "aggregates": aggregates,
        "diagnostics": diagnostics,
        "summary": {
            "num_cases": len(case_reports),
            "num_passing_cases": int(sum(bool(case["passed_case"]) for case in case_reports)),
            "all_cases_passed": all(bool(case["passed_case"]) for case in case_reports),
        },
    }


def _resolve_primary_metric(primary_metric: str, *, metrics_ks: Sequence[int]) -> str:
    """Resolve the requested primary metric against the available retrieval cutoffs."""

    if primary_metric != _DEFAULT_RETRIEVAL_PRIMARY_METRIC:
        return primary_metric
    if 10 in metrics_ks:
        return primary_metric
    return f"ndcg_at_{metrics_ks[-1]}"


def _extract_corpus_records(dataset, *, text_columns: Sequence[str]) -> dict[str, str]:
    """Extract document ids and joined text fields from a corpus split."""

    required_id_column = "_id"
    if required_id_column not in dataset.column_names:
        raise ValueError(
            f"Corpus split must contain {required_id_column!r}; available columns are {dataset.column_names}."
        )

    records: dict[str, str] = {}
    for row in dataset:
        pieces = [str(row[column]).strip() for column in text_columns if column in row and str(row[column]).strip()]
        if not pieces:
            continue
        records[str(row[required_id_column])] = "\n\n".join(pieces)
    if not records:
        raise ValueError(
            "Corpus split did not contain any usable text rows after filtering empty text columns "
            f"{tuple(text_columns)}."
        )
    return records


def _extract_query_records(dataset, *, text_column: str) -> dict[str, str]:
    """Extract query ids and text from a query split."""

    required_id_column = "_id"
    if required_id_column not in dataset.column_names or text_column not in dataset.column_names:
        raise ValueError(
            "Query split must contain '_id' and the requested text column. "
            f"Available columns are {dataset.column_names}."
        )
    return {str(row[required_id_column]): str(row[text_column]) for row in dataset}


def _extract_qrels_records(dataset) -> dict[str, dict[str, float]]:
    """Extract qrels into a nested mapping keyed by query id then document id."""

    required_columns = {"query-id", "corpus-id", "score"}
    if not required_columns.issubset(dataset.column_names):
        raise ValueError(
            f"Qrels split must contain columns {sorted(required_columns)}; available columns are {dataset.column_names}."
        )

    qrels: dict[str, dict[str, float]] = {}
    for row in dataset:
        qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = float(row["score"])
    return qrels


def _filter_qrels_to_available_corpus(
    qrels: Mapping[str, Mapping[str, float]],
    queries: Mapping[str, str],
    *,
    corpus_ids: set[str],
) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    """Drop qrel edges that point to unavailable corpus rows and remove empty queries."""

    filtered_qrels: dict[str, dict[str, float]] = {}
    filtered_queries: dict[str, str] = {}
    for query_id, relevant in qrels.items():
        filtered_relevant = {
            doc_id: float(score)
            for doc_id, score in relevant.items()
            if doc_id in corpus_ids and float(score) > 0.0
        }
        if not filtered_relevant or query_id not in queries:
            continue
        filtered_qrels[query_id] = filtered_relevant
        filtered_queries[query_id] = queries[query_id]
    if not filtered_qrels:
        raise ValueError("No qrels remained after filtering against the available corpus rows.")
    return filtered_qrels, filtered_queries


def _dense_score_matrix(
    queries: Tensor,
    corpus: Tensor,
    *,
    max_elements: int,
) -> Tensor:
    """Compute a dense query-document score matrix when the full matrix is still reasonable."""

    queries = l2_normalize(torch.as_tensor(queries, dtype=torch.float32), eps=1e-8)
    corpus = l2_normalize(torch.as_tensor(corpus, dtype=torch.float32), eps=1e-8)
    num_elements = int(queries.shape[0] * corpus.shape[0])
    if num_elements > max_elements:
        raise ValueError(
            "The dense query-document score matrix would contain "
            f"{num_elements} elements, which exceeds max_dense_score_elements={max_elements}. "
            "Lower the query/corpus limits or use chunked top-k retrieval instead."
        )
    return torch.matmul(queries, corpus.transpose(0, 1))


def _dense_topk_search(
    queries: Tensor,
    corpus: Tensor,
    *,
    top_k: int,
    max_elements: int,
) -> tuple[Tensor, Tensor]:
    """Return dense top-k scores and indices without materializing oversized full matrices."""

    queries = l2_normalize(torch.as_tensor(queries, dtype=torch.float32), eps=1e-8)
    corpus = l2_normalize(torch.as_tensor(corpus, dtype=torch.float32), eps=1e-8)
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, received {top_k}.")
    if max_elements <= 0:
        raise ValueError(f"max_elements must be positive, received {max_elements}.")

    resolved_top_k = min(int(top_k), int(corpus.shape[0]))
    num_elements = int(queries.shape[0] * corpus.shape[0])
    if num_elements <= max_elements:
        dense_scores = torch.matmul(queries, corpus.transpose(0, 1))
        topk = torch.topk(dense_scores, k=resolved_top_k, dim=-1)
        return topk.values, topk.indices

    query_chunk_size = max(1, min(int(queries.shape[0]), int(max_elements // max(1, corpus.shape[0]))))
    if query_chunk_size == 1:
        corpus_chunk_size = max(1, min(int(corpus.shape[0]), int(max_elements)))
    else:
        corpus_chunk_size = int(corpus.shape[0])

    top_scores_chunks: list[Tensor] = []
    top_indices_chunks: list[Tensor] = []
    for query_start in range(0, int(queries.shape[0]), query_chunk_size):
        query_end = min(query_start + query_chunk_size, int(queries.shape[0]))
        query_chunk = queries[query_start:query_end]
        best_scores = torch.full(
            (query_chunk.shape[0], resolved_top_k),
            fill_value=float("-inf"),
            dtype=query_chunk.dtype,
            device=query_chunk.device,
        )
        best_indices = torch.zeros(
            (query_chunk.shape[0], resolved_top_k),
            dtype=torch.long,
            device=query_chunk.device,
        )
        for corpus_start in range(0, int(corpus.shape[0]), corpus_chunk_size):
            corpus_end = min(corpus_start + corpus_chunk_size, int(corpus.shape[0]))
            corpus_chunk = corpus[corpus_start:corpus_end]
            scores = torch.matmul(query_chunk, corpus_chunk.transpose(0, 1))
            local_k = min(resolved_top_k, int(scores.shape[-1]))
            local_top = torch.topk(scores, k=local_k, dim=-1)
            local_scores = local_top.values
            local_indices = local_top.indices + corpus_start
            combined_scores = torch.cat([best_scores, local_scores], dim=-1)
            combined_indices = torch.cat([best_indices, local_indices], dim=-1)
            keep_positions = torch.topk(combined_scores, k=resolved_top_k, dim=-1).indices
            best_scores = combined_scores.gather(dim=-1, index=keep_positions)
            best_indices = combined_indices.gather(dim=-1, index=keep_positions)
        top_scores_chunks.append(best_scores)
        top_indices_chunks.append(best_indices)
    return torch.cat(top_scores_chunks, dim=0), torch.cat(top_indices_chunks, dim=0)


def _build_retrieval_model(module_name: str, config: GRABConfig):
    """Instantiate a retrieval model in evaluation mode."""

    if module_name == "hs":
        return HSGRAB(config).eval()
    if module_name == "cs":
        return CSGRAB(config).eval()
    return HybridGRAB(config).eval()


def _build_mark_signal(base_logits: Tensor, *, mode: str) -> Tensor:
    """Build an unsupervised mark signal from candidate similarity scores."""

    if mode == "similarity":
        return base_logits.clone()
    if mode == "centered_similarity":
        return base_logits - base_logits.mean(dim=-1, keepdim=True)
    top_indices = base_logits.argmax(dim=-1, keepdim=True)
    mark_signal = torch.full_like(base_logits, -1.0)
    return mark_signal.scatter(dim=-1, index=top_indices, value=1.0)


def _summarize_rankings(
    rankings: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, float]],
    *,
    ks: Sequence[int],
) -> dict[str, float]:
    """Summarize ranked document ids against qrels with standard retrieval metrics."""

    metrics: dict[str, list[float]] = {}
    for query_id, doc_ids in rankings.items():
        relevant = qrels.get(query_id, {})
        for k in ks:
            metrics.setdefault(f"ndcg_at_{k}", []).append(_ndcg_at_k(doc_ids, relevant, k=k))
            metrics.setdefault(f"recall_at_{k}", []).append(_recall_at_k(doc_ids, relevant, k=k))
            metrics.setdefault(f"mrr_at_{k}", []).append(_mrr_at_k(doc_ids, relevant, k=k))

    return {
        metric_name: float(sum(values) / len(values)) if values else 0.0
        for metric_name, values in metrics.items()
    }


def _candidate_pool_diagnostics(
    candidate_indices: Tensor,
    *,
    corpus_ids: Sequence[str],
    query_ids: Sequence[str],
    qrels: Mapping[str, Mapping[str, float]],
) -> dict[str, float]:
    """Measure how much relevant evidence survives the dense top-k candidate pool."""

    hit_values = []
    recall_values = []
    for row_index, query_id in enumerate(query_ids):
        relevant = {doc_id for doc_id, score in qrels.get(query_id, {}).items() if score > 0.0}
        if not relevant:
            continue
        pool_doc_ids = {corpus_ids[int(index)] for index in candidate_indices[row_index].tolist()}
        hits = len(relevant & pool_doc_ids)
        hit_values.append(1.0 if hits > 0 else 0.0)
        recall_values.append(hits / len(relevant))

    if not hit_values:
        return {"candidate_pool_hit_rate": 0.0, "candidate_pool_recall_mean": 0.0}
    return {
        "candidate_pool_hit_rate": float(sum(hit_values) / len(hit_values)),
        "candidate_pool_recall_mean": float(sum(recall_values) / len(recall_values)),
    }


def _rankings_from_indices(
    corpus_ids: Sequence[str],
    ranked_indices: Tensor,
    *,
    query_ids: Sequence[str],
) -> dict[str, list[str]]:
    """Convert ranked corpus indices into ranked corpus-id lists per query."""

    rankings: dict[str, list[str]] = {}
    for row_index, query_id in enumerate(query_ids):
        rankings[str(query_id)] = [str(corpus_ids[int(index)]) for index in ranked_indices[row_index].tolist()]
    return rankings


def _ndcg_at_k(doc_ids: Sequence[str], relevant: Mapping[str, float], *, k: int) -> float:
    """Compute nDCG@k for one ranked list."""

    gains = [float(relevant.get(doc_id, 0.0)) for doc_id in doc_ids[:k]]
    dcg = sum(((2.0**gain) - 1.0) / math.log2(rank + 2.0) for rank, gain in enumerate(gains))
    ideal_gains = sorted((float(score) for score in relevant.values() if score > 0.0), reverse=True)[:k]
    if not ideal_gains:
        return 0.0
    idcg = sum(((2.0**gain) - 1.0) / math.log2(rank + 2.0) for rank, gain in enumerate(ideal_gains))
    if idcg <= 0.0:
        return 0.0
    return float(dcg / idcg)


def _recall_at_k(doc_ids: Sequence[str], relevant: Mapping[str, float], *, k: int) -> float:
    """Compute recall@k for one ranked list."""

    relevant_ids = {doc_id for doc_id, score in relevant.items() if score > 0.0}
    if not relevant_ids:
        return 0.0
    hits = len(relevant_ids.intersection(doc_ids[:k]))
    return float(hits / len(relevant_ids))


def _mrr_at_k(doc_ids: Sequence[str], relevant: Mapping[str, float], *, k: int) -> float:
    """Compute MRR@k for one ranked list."""

    relevant_ids = {doc_id for doc_id, score in relevant.items() if score > 0.0}
    if not relevant_ids:
        return 0.0
    for rank, doc_id in enumerate(doc_ids[:k], start=1):
        if doc_id in relevant_ids:
            return float(1.0 / rank)
    return 0.0


def _default_retrieval_config(module_name: str, *, hidden_dim: int, num_memories: int) -> GRABConfig:
    """Build a conservative default GRAB config for retrieval reranking."""

    metrics_top_k = min(10, num_memories)
    if module_name == "hs":
        return GRABConfig(
            hidden_dim=hidden_dim,
            num_memories=num_memories,
            num_steps=2,
            beta=8.0,
            gate_init=0.35,
            anchor_mode="sequence_mean",
            metrics_top_k=metrics_top_k,
        )
    if module_name == "cs":
        return GRABConfig(
            hidden_dim=hidden_dim,
            num_memories=num_memories,
            num_steps=3,
            eta=1.0,
            lambda_base=1.0,
            tau=0.25,
            temperature=0.75,
            use_entropy_reg=True,
            entropy_reg_weight=0.25,
            use_load_balance_reg=False,
            metrics_top_k=metrics_top_k,
        )
    return GRABConfig(
        hidden_dim=hidden_dim,
        num_memories=num_memories,
        num_steps=2,
        beta=8.0,
        eta=1.0,
        lambda_base=1.0,
        tau=0.25,
        gate_init=0.35,
        temperature=0.5,
        anchor_mode="sequence_mean",
        metrics_top_k=metrics_top_k,
    )


def _adapt_config_for_retrieval(config: GRABConfig, *, hidden_dim: int, num_memories: int) -> GRABConfig:
    """Adapt a config so retrieval candidate pools match the loaded benchmark."""

    data = config.to_dict()
    data["hidden_dim"] = hidden_dim
    data["num_memories"] = num_memories
    data["metrics_top_k"] = min(int(data.get("metrics_top_k", 1)), num_memories)
    if data.get("top_k") is not None:
        data["top_k"] = min(int(data["top_k"]), num_memories)
    return GRABConfig.from_dict(data)


def _module_variant_name(module_name: str) -> str:
    """Convert a module name into a report-facing variant label."""

    if module_name == "hs":
        return "hs_grab"
    if module_name == "cs":
        return "cs_grab"
    return "hybrid_grab"


def _accumulate_diagnostics(
    buckets: dict[str, list[float]],
    module_name: str,
    metrics: Mapping[str, Tensor],
) -> None:
    """Accumulate a small set of numeric model diagnostics across query batches."""

    if module_name == "hs":
        _append_metric_mean(buckets, "cosine_delta_mean", metrics.get("cosine_delta"))
        _append_metric_mean(buckets, "coeff_entropy_mean", metrics.get("coeff_entropy"))
        _append_metric_mean(buckets, "retrieval_norm_mean", metrics.get("retrieval_norm"))
    elif module_name == "cs":
        _append_metric_mean(buckets, "coeff_entropy_mean", metrics.get("coeff_entropy"))
        _append_metric_mean(buckets, "top_k_mass_mean", metrics.get("top_k_mass"))
        _append_metric_mean(buckets, "output_logit_norm_mean", metrics.get("output_logit_norm"))
    else:
        _append_metric_mean(buckets, "hs_cosine_delta_mean", metrics.get("hs_cosine_delta"))
        _append_metric_mean(buckets, "cs_coeff_entropy_mean", metrics.get("cs_coeff_entropy"))
        _append_metric_mean(buckets, "hybrid_retrieval_norm_mean", metrics.get("hybrid_retrieval_norm"))


def _append_metric_mean(buckets: dict[str, list[float]], name: str, value: Tensor | None) -> None:
    """Append the mean of a tensor metric when it is available."""

    if value is None:
        return
    tensor = torch.as_tensor(value, dtype=torch.float32)
    if tensor.numel() == 0:
        return
    buckets.setdefault(name, []).append(float(tensor.mean().item()))


def _finalize_diagnostics(buckets: Mapping[str, Sequence[float]]) -> dict[str, float]:
    """Average accumulated diagnostic buckets into one summary mapping."""

    return {
        key: float(sum(values) / len(values))
        for key, values in buckets.items()
        if values
    }


def _aggregate_variant_metrics(
    case_reports: Sequence[Mapping[str, Any]],
    *,
    module_variant: str,
) -> dict[str, dict[str, dict[str, int | float]]]:
    """Aggregate numeric case summaries across the module and baseline variants."""

    buckets: dict[str, dict[str, list[float]]] = {}
    for case in case_reports:
        variants = {module_variant: case["module_summary"], **case["baselines"]}
        for variant_name, metrics in variants.items():
            variant_bucket = buckets.setdefault(variant_name, {})
            for metric_name, value in metrics.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                variant_bucket.setdefault(metric_name, []).append(float(value))

    return {
        variant_name: {
            metric_name: _summarize_numeric(values)
            for metric_name, values in metric_buckets.items()
        }
        for variant_name, metric_buckets in buckets.items()
    }


def _aggregate_diagnostics(
    case_reports: Sequence[Mapping[str, Any]],
    *,
    module_variant: str,
) -> dict[str, dict[str, float]]:
    """Aggregate diagnostic summaries across splits."""

    buckets: dict[str, dict[str, list[float]]] = {}
    for case in case_reports:
        variants = {
            module_variant: case["diagnostics"].get(module_variant, {}),
            _DEFAULT_RETRIEVAL_BASELINE: case["diagnostics"].get(_DEFAULT_RETRIEVAL_BASELINE, {}),
        }
        for variant_name, diagnostics in variants.items():
            variant_bucket = buckets.setdefault(variant_name, {})
            for metric_name, value in diagnostics.items():
                variant_bucket.setdefault(metric_name, []).append(float(value))

    return {
        variant_name: {
            metric_name: float(sum(values) / len(values))
            for metric_name, values in metric_buckets.items()
            if values
        }
        for variant_name, metric_buckets in buckets.items()
    }


def _summarize_numeric(values: Iterable[float]) -> dict[str, int | float]:
    """Summarize numeric values with deterministic mean/std/min/max statistics."""

    sample = [float(value) for value in values]
    if not sample:
        raise ValueError("expected at least one numeric value to summarize.")
    mean = sum(sample) / len(sample)
    variance = sum((value - mean) ** 2 for value in sample) / len(sample)
    return {
        "count": len(sample),
        "mean": float(mean),
        "std": float(math.sqrt(variance)),
        "min": float(min(sample)),
        "max": float(max(sample)),
    }


def _format_summary(summary: Mapping[str, int | float] | None) -> str:
    """Format a mean/std summary pair for Markdown output."""

    if summary is None:
        return "-"
    return f"{summary['mean']:.4f} +/- {summary['std']:.4f}"


__all__ = [
    "load_hf_retrieval_data",
    "render_hf_retrieval_hypothesis_markdown",
    "run_hf_retrieval_hypothesis",
]
