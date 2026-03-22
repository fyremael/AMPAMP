from __future__ import annotations

import re
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .config import GRABConfig
from .downstream import (
    evaluate_torch_downstream_case,
    finalize_torch_downstream_hypothesis_report,
    render_downstream_hypothesis_markdown,
)
from .householder import l2_normalize

try:
    from datasets import load_dataset
except ImportError:  # pragma: no cover - exercised when datasets support is unavailable.
    load_dataset = None

try:
    from transformers import AutoModel, AutoTokenizer
except ImportError:  # pragma: no cover - exercised when transformer support is unavailable.
    AutoModel = None
    AutoTokenizer = None


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9']+")
_HF_MODULES = {"hs", "cs", "hybrid"}
_HF_ENCODERS = {"hash", "transformer"}
_HF_MARK_SIGNAL_MODES = {"similarity", "centered_similarity", "self_top1"}


class _TextDataset(Dataset[str]):
    """Simple dataset wrapper for batched text encoding."""

    def __init__(self, texts: Sequence[str]) -> None:
        self._texts = [str(text) for text in texts]

    def __len__(self) -> int:
        return len(self._texts)

    def __getitem__(self, index: int) -> str:
        return self._texts[index]


def load_hf_text_classification_data(
    dataset_name: str,
    *,
    subset_name: str | None = None,
    train_split: str = "train",
    eval_splits: Sequence[str] = ("test",),
    text_column: str | None = None,
    label_column: str = "label",
    max_train_examples: int | None = None,
    max_eval_examples: int | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    """Load a Hugging Face text classification dataset into plain Python records."""

    if load_dataset is None:
        raise ImportError(
            "Hugging Face dataset loading requires the `datasets` package. Install `grab[hf]` or install datasets directly."
        )
    if not dataset_name:
        raise ValueError("dataset_name must be a non-empty string.")
    if not eval_splits:
        raise ValueError("eval_splits must contain at least one split name.")
    if max_train_examples is not None and max_train_examples <= 0:
        raise ValueError("max_train_examples must be positive when provided.")
    if max_eval_examples is not None and max_eval_examples <= 0:
        raise ValueError("max_eval_examples must be positive when provided.")

    train_dataset = load_dataset(dataset_name, subset_name, split=train_split)
    train_dataset = _maybe_limit_dataset(train_dataset, max_examples=max_train_examples, seed=seed)
    resolved_text_column = text_column or _infer_text_column(train_dataset[0], label_column=label_column)
    label_names = _infer_label_names(train_dataset, label_column=label_column)

    train_records = _extract_text_records(
        train_dataset,
        text_column=resolved_text_column,
        label_column=label_column,
    )

    eval_records: dict[str, dict[str, Any]] = {}
    for offset, split_name in enumerate(eval_splits):
        split_dataset = load_dataset(dataset_name, subset_name, split=split_name)
        split_dataset = _maybe_limit_dataset(split_dataset, max_examples=max_eval_examples, seed=seed + offset + 1)
        eval_records[str(split_name)] = _extract_text_records(
            split_dataset,
            text_column=resolved_text_column,
            label_column=label_column,
        )

    return {
        "dataset_name": dataset_name,
        "subset_name": subset_name,
        "text_column": resolved_text_column,
        "label_column": label_column,
        "label_names": label_names,
        "train": train_records,
        "eval": eval_records,
    }


def encode_texts(
    texts: Sequence[str],
    *,
    encoder: str = "hash",
    feature_dim: int = 256,
    batch_size: int = 128,
    lowercase: bool = True,
    transformer_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    max_length: int = 256,
    device: str | None = None,
) -> Tensor:
    """Encode a batch of texts using a deterministic hash encoder or a transformer model."""

    encoder_name = encoder.lower()
    if encoder_name not in _HF_ENCODERS:
        raise ValueError(f"encoder must be one of {sorted(_HF_ENCODERS)}.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if encoder_name == "hash":
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive for the hash encoder.")
        return _encode_texts_hash(
            texts,
            feature_dim=feature_dim,
            batch_size=batch_size,
            lowercase=lowercase,
        )

    return _encode_texts_transformer(
        texts,
        batch_size=batch_size,
        model_name=transformer_model_name,
        max_length=max_length,
        device=device,
    )


def build_text_classification_grab_inputs(
    module_name: str,
    *,
    train_texts: Sequence[str],
    train_labels: Sequence[int],
    eval_texts: Sequence[str],
    eval_labels: Sequence[int],
    encoder: str = "hash",
    feature_dim: int = 256,
    batch_size: int = 128,
    beta: float = 8.0,
    lowercase: bool = True,
    transformer_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    max_length: int = 256,
    device: str | None = None,
    mark_signal_mode: str = "similarity",
    eps: float = 1e-8,
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Build runner-format GRAB inputs from text classification examples."""

    module_name = module_name.lower()
    if module_name not in _HF_MODULES:
        raise ValueError(f"module_name must be one of {sorted(_HF_MODULES)}.")
    mark_signal_mode = mark_signal_mode.lower()
    if mark_signal_mode not in _HF_MARK_SIGNAL_MODES:
        raise ValueError(f"mark_signal_mode must be one of {sorted(_HF_MARK_SIGNAL_MODES)}.")

    train_label_tensor = _as_label_tensor(train_labels, name="train_labels")
    eval_label_tensor = _as_label_tensor(eval_labels, name="eval_labels")
    if train_label_tensor.numel() == 0:
        raise ValueError("train_labels must contain at least one label.")
    if eval_label_tensor.numel() == 0:
        raise ValueError("eval_labels must contain at least one label.")
    train_label_tensor, eval_label_tensor, label_id_map = _remap_label_tensors(train_label_tensor, eval_label_tensor)

    train_features = encode_texts(
        train_texts,
        encoder=encoder,
        feature_dim=feature_dim,
        batch_size=batch_size,
        lowercase=lowercase,
        transformer_model_name=transformer_model_name,
        max_length=max_length,
        device=device,
    )
    eval_features = encode_texts(
        eval_texts,
        encoder=encoder,
        feature_dim=feature_dim,
        batch_size=batch_size,
        lowercase=lowercase,
        transformer_model_name=transformer_model_name,
        max_length=max_length,
        device=device,
    )

    num_classes = int(torch.max(torch.cat([train_label_tensor, eval_label_tensor])).item()) + 1
    memory = _build_class_prototypes(train_features, train_label_tensor, num_classes=num_classes, eps=eps)
    inputs, metadata = _build_inputs_from_features(
        module_name,
        eval_features=eval_features,
        eval_labels=eval_label_tensor,
        memory=memory,
        beta=beta,
        mark_signal_mode=mark_signal_mode,
        eps=eps,
        encoder=encoder,
    )
    metadata["num_classes"] = num_classes
    metadata["feature_dim"] = int(eval_features.shape[-1])
    metadata["num_train_examples"] = len(train_texts)
    metadata["num_eval_examples"] = len(eval_texts)
    metadata["label_id_map"] = {str(key): value for key, value in label_id_map.items()}
    return inputs, metadata


def run_hf_text_classification_hypothesis(
    *,
    module_name: str,
    dataset_name: str,
    subset_name: str | None = None,
    config_path: str | Path | None = None,
    train_split: str = "train",
    eval_splits: Sequence[str] = ("test",),
    text_column: str | None = None,
    label_column: str = "label",
    max_train_examples: int | None = 20000,
    max_eval_examples: int | None = 4000,
    encoder: str = "hash",
    feature_dim: int = 256,
    batch_size: int = 128,
    lowercase: bool = True,
    transformer_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    max_length: int = 256,
    device: str | None = None,
    mark_signal_mode: str = "similarity",
    primary_metric: str | None = None,
    baseline_variant: str | None = None,
    goal: str | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    """Run a downstream hypothesis study on a Hugging Face text classification dataset."""

    dataset_bundle = load_hf_text_classification_data(
        dataset_name,
        subset_name=subset_name,
        train_split=train_split,
        eval_splits=eval_splits,
        text_column=text_column,
        label_column=label_column,
        max_train_examples=max_train_examples,
        max_eval_examples=max_eval_examples,
        seed=seed,
    )

    train_records = dataset_bundle["train"]
    case_reports = []
    resolved_config: GRABConfig | None = None
    configured = load_grab_config_file_once(config_path) if config_path is not None else None
    resolved_feature_dim = feature_dim

    for split_name, split_records in dataset_bundle["eval"].items():
        inputs, input_metadata = build_text_classification_grab_inputs(
            module_name,
            train_texts=train_records["texts"],
            train_labels=train_records["labels"],
            eval_texts=split_records["texts"],
            eval_labels=split_records["labels"],
            encoder=encoder,
            feature_dim=feature_dim,
            batch_size=batch_size,
            beta=8.0 if configured is None else configured.beta,
            lowercase=lowercase,
            transformer_model_name=transformer_model_name,
            max_length=max_length,
            device=device,
            mark_signal_mode=mark_signal_mode,
        )
        resolved_feature_dim = int(input_metadata["feature_dim"])
        if resolved_config is None:
            if configured is None:
                resolved_config = _default_text_config(
                    module_name,
                    hidden_dim=resolved_feature_dim,
                    num_memories=int(
                        inputs["memory"].shape[0] if "memory" in inputs else inputs["base_logits"].shape[-1]
                    ),
                )
            else:
                resolved_config = _adapt_config_for_text_task(
                    configured,
                    hidden_dim=resolved_feature_dim,
                    num_memories=int(
                        inputs["memory"].shape[0] if "memory" in inputs else inputs["base_logits"].shape[-1]
                    ),
                )

        case_reports.append(
            evaluate_torch_downstream_case(
                module_name,
                resolved_config,
                inputs,
                case_name=str(split_name),
                input_path=f"{dataset_name}:{split_name}",
                extra_metadata=input_metadata,
            )
        )

    assert resolved_config is not None
    return finalize_torch_downstream_hypothesis_report(
        module_name,
        resolved_config,
        case_reports,
        source_metadata={
            "backend": "torch",
            "study": "hf_text_classification_hypothesis",
            "module": module_name.lower(),
            "dataset_name": dataset_name,
            "subset_name": subset_name,
            "train_split": train_split,
            "eval_splits": list(eval_splits),
            "encoder": encoder,
            "feature_dim": resolved_feature_dim,
            "num_cases": len(case_reports),
            "label_names": list(dataset_bundle["label_names"]),
            "text_column": dataset_bundle["text_column"],
            "label_column": dataset_bundle["label_column"],
        },
        primary_metric=primary_metric,
        baseline_variant=baseline_variant,
        goal=goal,
    )


def render_hf_text_classification_hypothesis_markdown(report: Mapping[str, Any]) -> str:
    """Render the Hugging Face text hypothesis report using the shared downstream format."""

    return render_downstream_hypothesis_markdown(report)


def load_grab_config_file_once(path: str | Path) -> GRABConfig:
    """Load a GRAB config from disk once for the HF text runner."""

    from .runner import load_grab_config_file

    return load_grab_config_file(path)


def _encode_texts_hash(
    texts: Sequence[str],
    *,
    feature_dim: int,
    batch_size: int,
    lowercase: bool,
) -> Tensor:
    """Encode texts with a deterministic signed hashing bag-of-words encoder."""

    dataset = _TextDataset(texts)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=list)
    encoded_batches = []
    for batch_texts in loader:
        batch_vectors = torch.zeros(len(batch_texts), feature_dim, dtype=torch.float32)
        for row_index, text in enumerate(batch_texts):
            tokens = _TOKEN_PATTERN.findall(text.lower() if lowercase else text)
            if not tokens:
                continue
            for token in tokens:
                token_bytes = token.encode("utf-8", errors="ignore")
                bucket = zlib.crc32(token_bytes) % feature_dim
                sign = -1.0 if (zlib.adler32(token_bytes) % 2) else 1.0
                batch_vectors[row_index, bucket] += sign
        encoded_batches.append(l2_normalize(batch_vectors, eps=1e-8))
    return torch.cat(encoded_batches, dim=0) if encoded_batches else torch.zeros(0, feature_dim, dtype=torch.float32)


def _encode_texts_transformer(
    texts: Sequence[str],
    *,
    batch_size: int,
    model_name: str,
    max_length: int,
    device: str | None,
) -> Tensor:
    """Encode texts with a transformer model using mean pooling."""

    if AutoTokenizer is None or AutoModel is None:
        raise ImportError(
            "Transformer encoding requires the `transformers` package. Install it directly or use an environment with transformers available."
        )
    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(resolved_device)
    model.eval()

    dataset = _TextDataset(texts)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=list)
    encoded_batches = []
    with torch.inference_mode():
        for batch_texts in loader:
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(resolved_device) for key, value in encoded.items()}
            outputs = model(**encoded)
            attention_mask = encoded["attention_mask"].unsqueeze(-1)
            pooled = (outputs.last_hidden_state * attention_mask).sum(dim=1)
            pooled = pooled / attention_mask.sum(dim=1).clamp_min(1)
            encoded_batches.append(l2_normalize(pooled.detach().cpu(), eps=1e-8))
    return torch.cat(encoded_batches, dim=0)


def _build_class_prototypes(
    features: Tensor,
    labels: Tensor,
    *,
    num_classes: int,
    eps: float,
) -> Tensor:
    """Build normalized class prototypes from labeled feature vectors."""

    prototypes = torch.zeros(num_classes, features.shape[-1], dtype=torch.float32)
    counts = torch.zeros(num_classes, dtype=torch.long)
    for index in range(features.shape[0]):
        label = int(labels[index].item())
        prototypes[label] += features[index]
        counts[label] += 1

    missing_classes = torch.nonzero(counts == 0, as_tuple=False).flatten().tolist()
    if missing_classes:
        raise ValueError(
            "Each class must appear at least once in the training split to build prototypes; "
            f"missing class ids {missing_classes}."
        )
    prototypes = prototypes / counts.unsqueeze(-1).to(dtype=prototypes.dtype)
    return l2_normalize(prototypes, eps=eps)


def _build_inputs_from_features(
    module_name: str,
    *,
    eval_features: Tensor,
    eval_labels: Tensor,
    memory: Tensor,
    beta: float,
    mark_signal_mode: str,
    eps: float,
    encoder: str,
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Build runner-format tensors from encoded text features."""

    base_logits = beta * torch.matmul(eval_features, memory.transpose(0, 1))
    mark_signal = _build_mark_signal(base_logits, mode=mark_signal_mode)
    target = memory[eval_labels]

    metadata = {
        "source": "huggingface_text",
        "encoder": encoder,
        "mark_signal_mode": mark_signal_mode,
        "num_eval_examples": int(eval_features.shape[0]),
    }
    if module_name == "hs":
        return {
            "x": l2_normalize(eval_features, eps=eps),
            "memory": memory,
            "labels": eval_labels,
            "target": target,
        }, metadata
    if module_name == "cs":
        return {
            "base_logits": base_logits,
            "mark_signal": mark_signal,
            "labels": eval_labels,
        }, metadata
    return {
        "x": l2_normalize(eval_features, eps=eps),
        "memory": memory,
        "base_logits": base_logits,
        "mark_signal": mark_signal,
        "labels": eval_labels,
        "target": target,
    }, metadata


def _build_mark_signal(base_logits: Tensor, *, mode: str) -> Tensor:
    """Build a mark signal from similarity-derived base logits."""

    if mode == "similarity":
        return base_logits.clone()
    if mode == "centered_similarity":
        return base_logits - base_logits.mean(dim=-1, keepdim=True)
    top_indices = base_logits.argmax(dim=-1, keepdim=True)
    mark_signal = torch.full_like(base_logits, -1.0)
    return mark_signal.scatter(dim=-1, index=top_indices, value=1.0)


def _default_text_config(module_name: str, *, hidden_dim: int, num_memories: int) -> GRABConfig:
    """Build a conservative default GRAB config for text prototype evaluation."""

    if module_name == "hs":
        return GRABConfig(
            hidden_dim=hidden_dim,
            num_memories=num_memories,
            num_steps=2,
            beta=8.0,
            gate_init=0.5,
            anchor_mode="sequence_mean",
            metrics_top_k=1,
        )
    if module_name == "cs":
        return GRABConfig(
            hidden_dim=max(hidden_dim, num_memories),
            num_memories=num_memories,
            num_steps=3,
            eta=1.0,
            lambda_base=1.0,
            tau=1.0,
            temperature=0.75,
            use_entropy_reg=True,
            entropy_reg_weight=0.25,
            use_load_balance_reg=False,
            metrics_top_k=1,
        )
    return GRABConfig(
        hidden_dim=hidden_dim,
        num_memories=num_memories,
        num_steps=2,
        beta=8.0,
        eta=1.0,
        lambda_base=1.0,
        tau=0.25,
        gate_init=0.5,
        temperature=0.5,
        anchor_mode="sequence_mean",
        metrics_top_k=1,
    )


def _adapt_config_for_text_task(config: GRABConfig, *, hidden_dim: int, num_memories: int) -> GRABConfig:
    """Adapt a config so its hidden and memory dimensions match the loaded text task."""

    data = config.to_dict()
    data["hidden_dim"] = hidden_dim
    data["num_memories"] = num_memories
    if data.get("top_k") is not None:
        data["top_k"] = min(int(data["top_k"]), num_memories)
    return GRABConfig.from_dict(data)


def _infer_text_column(example: Mapping[str, Any], *, label_column: str) -> str:
    """Infer a likely text column from a dataset example."""

    candidates = [
        key
        for key, value in example.items()
        if key != label_column and isinstance(value, str)
    ]
    preferred_order = ("text", "sentence", "content", "review", "question", "title")
    for preferred in preferred_order:
        if preferred in candidates:
            return preferred
    if not candidates:
        raise ValueError(
            "Could not infer a text column from the dataset example. Pass text_column explicitly."
        )
    return candidates[0]


def _infer_label_names(dataset, *, label_column: str) -> list[str]:
    """Infer human-readable label names from dataset features when available."""

    feature = dataset.features.get(label_column)
    if feature is not None and hasattr(feature, "names") and feature.names is not None:
        return [str(name) for name in feature.names]
    labels = sorted({int(value) for value in dataset[label_column]})
    return [str(label) for label in labels]


def _extract_text_records(
    dataset,
    *,
    text_column: str,
    label_column: str,
) -> dict[str, Any]:
    """Extract text and label lists from a Hugging Face dataset split."""

    if text_column not in dataset.column_names:
        raise ValueError(
            f"text_column {text_column!r} is not present in dataset columns {dataset.column_names}."
        )
    if label_column not in dataset.column_names:
        raise ValueError(
            f"label_column {label_column!r} is not present in dataset columns {dataset.column_names}."
        )
    texts = [str(text) for text in dataset[text_column]]
    labels = [int(label) for label in dataset[label_column]]
    return {"texts": texts, "labels": labels}


def _maybe_limit_dataset(dataset, *, max_examples: int | None, seed: int):
    """Apply a deterministic shuffle-and-limit operation to a dataset split."""

    if max_examples is None or len(dataset) <= max_examples:
        return dataset
    return dataset.shuffle(seed=seed).select(range(max_examples))


def _as_label_tensor(labels: Sequence[int], *, name: str) -> Tensor:
    """Convert label ids into a 1D torch tensor."""

    label_tensor = torch.as_tensor(labels, dtype=torch.long)
    if label_tensor.ndim != 1:
        raise ValueError(f"{name} must be a 1D sequence of integer labels; received shape {tuple(label_tensor.shape)}.")
    return label_tensor


def _remap_label_tensors(train_labels: Tensor, eval_labels: Tensor) -> tuple[Tensor, Tensor, dict[int, int]]:
    """Remap arbitrary integer labels to a contiguous zero-based range."""

    unique_labels = sorted({int(label) for label in train_labels.tolist()} | {int(label) for label in eval_labels.tolist()})
    label_id_map = {label: index for index, label in enumerate(unique_labels)}
    remapped_train = torch.as_tensor([label_id_map[int(label)] for label in train_labels.tolist()], dtype=torch.long)
    remapped_eval = torch.as_tensor([label_id_map[int(label)] for label in eval_labels.tolist()], dtype=torch.long)
    return remapped_train, remapped_eval, label_id_map


__all__ = [
    "build_text_classification_grab_inputs",
    "encode_texts",
    "load_hf_text_classification_data",
    "render_hf_text_classification_hypothesis_markdown",
    "run_hf_text_classification_hypothesis",
]
