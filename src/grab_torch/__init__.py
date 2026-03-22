from .ablations import render_ablation_markdown, run_torch_ablation_suite
from .benchmarks import render_benchmark_markdown, run_torch_benchmark_suite
from .config import GRABConfig
from .downstream import (
    evaluate_torch_downstream_case,
    finalize_torch_downstream_hypothesis_report,
    load_torch_downstream_manifest,
    render_downstream_hypothesis_markdown,
    run_torch_downstream_hypothesis,
    run_torch_downstream_hypothesis_file,
)
from .eval_metrics import (
    classification_probabilities_from_hidden,
    summarize_classification_probabilities,
    summarize_hidden_classification,
)
from .experimental import MultiHeadHybridGRAB, ReScoredHybridGRAB, adapt_memory_bank
from .hf_text import (
    build_text_classification_grab_inputs,
    encode_texts,
    load_hf_text_classification_data,
    render_hf_text_classification_hypothesis_markdown,
    run_hf_text_classification_hypothesis,
)
from .hf_retrieval import (
    load_hf_retrieval_data,
    render_hf_retrieval_hypothesis_markdown,
    run_hf_retrieval_hypothesis,
)
from .hf_retrieval_training import (
    render_hf_retrieval_supervised_markdown,
    run_hf_retrieval_supervised_study,
)
from .householder import HouseholderOps, apply_householder, apply_two_reflections, l2_normalize
from .hypothesis import render_hypothesis_markdown, run_torch_hypothesis_suite
from .io import metrics_to_python, save_metrics_json
from .metrics import GRABMetrics
from .retrieval import RetrievalResult, masked_softmax, retrieve_direction, topk_masked_softmax
from .runner import (
    build_demo_inputs,
    load_grab_config_file,
    load_torch_experiment_inputs,
    render_experiment_markdown,
    run_torch_experiment,
)
from .hs_grab import HSGRAB
from .cs_grab import CSGRAB
from .hybrid import HybridGRAB

__all__ = [
    "GRABConfig",
    "GRABMetrics",
    "HouseholderOps",
    "l2_normalize",
    "apply_householder",
    "apply_two_reflections",
    "run_torch_ablation_suite",
    "render_ablation_markdown",
    "run_torch_benchmark_suite",
    "render_benchmark_markdown",
    "load_hf_text_classification_data",
    "encode_texts",
    "build_text_classification_grab_inputs",
    "run_hf_text_classification_hypothesis",
    "render_hf_text_classification_hypothesis_markdown",
    "load_hf_retrieval_data",
    "run_hf_retrieval_hypothesis",
    "render_hf_retrieval_hypothesis_markdown",
    "run_hf_retrieval_supervised_study",
    "render_hf_retrieval_supervised_markdown",
    "classification_probabilities_from_hidden",
    "summarize_classification_probabilities",
    "summarize_hidden_classification",
    "evaluate_torch_downstream_case",
    "finalize_torch_downstream_hypothesis_report",
    "load_torch_downstream_manifest",
    "run_torch_downstream_hypothesis",
    "run_torch_downstream_hypothesis_file",
    "render_downstream_hypothesis_markdown",
    "run_torch_hypothesis_suite",
    "render_hypothesis_markdown",
    "MultiHeadHybridGRAB",
    "ReScoredHybridGRAB",
    "adapt_memory_bank",
    "load_grab_config_file",
    "load_torch_experiment_inputs",
    "build_demo_inputs",
    "run_torch_experiment",
    "render_experiment_markdown",
    "metrics_to_python",
    "save_metrics_json",
    "RetrievalResult",
    "masked_softmax",
    "topk_masked_softmax",
    "retrieve_direction",
    "HSGRAB",
    "CSGRAB",
    "HybridGRAB",
]
