from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest


pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from grab_torch import (
    GRABConfig,
    build_demo_inputs,
    load_torch_downstream_manifest,
    metrics_to_python,
    render_downstream_hypothesis_markdown,
    run_torch_downstream_hypothesis,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
TEMP_ROOT = REPO_ROOT / ".pytest_tmp"
TEMP_ROOT.mkdir(exist_ok=True)


def _runner_config() -> GRABConfig:
    """Create a small torch config for downstream-manifest tests."""

    return GRABConfig(
        hidden_dim=8,
        num_memories=9,
        num_steps=2,
        beta=8.0,
        eta=1.0,
        lambda_base=1.0,
        tau=0.25,
        gate_init=0.5,
        temperature=0.35,
        anchor_mode="sequence_mean",
        use_entropy_reg=True,
        entropy_reg_weight=0.5,
        use_load_balance_reg=True,
        load_balance_reg_weight=1.0,
        metrics_top_k=1,
    )


def test_run_torch_downstream_hypothesis_on_hybrid_cases() -> None:
    """The downstream hypothesis harness should aggregate hybrid retrieval cases cleanly."""

    config = _runner_config()

    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
        temp_path = Path(temp_dir)
        config_path = temp_path / "config.yaml"
        case_paths: list[Path] = []
        for index, seed in enumerate((17, 23)):
            inputs, _ = build_demo_inputs("hybrid", config, seed=seed, batch_size=4, seq_len=3)
            case_path = temp_path / f"hybrid_case_{index}.json"
            case_path.write_text(json.dumps(metrics_to_python(inputs), indent=2), encoding="utf-8")
            case_paths.append(case_path)

        config_path.write_text(yaml.safe_dump(config.to_dict(), sort_keys=True), encoding="utf-8")
        manifest_path = temp_path / "manifest.yaml"
        manifest_path.write_text(
            yaml.safe_dump(
                {
                    "module": "hybrid",
                    "config_path": str(config_path),
                    "primary_metric": "output_target_cosine_mean",
                    "baseline_variant": "no_op",
                    "goal": "maximize",
                    "cases": [
                        {"name": "validation_a", "inputs_path": str(case_paths[0])},
                        {"name": "validation_b", "inputs_path": str(case_paths[1])},
                    ],
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )

        manifest = load_torch_downstream_manifest(manifest_path)
        report = run_torch_downstream_hypothesis(manifest)

        assert report["metadata"]["module"] == "hybrid"
        assert report["hypothesis"]["primary_metric"] == "output_target_cosine_mean"
        assert report["hypothesis"]["baseline_variant"] == "no_op"
        assert report["hypothesis"]["passed"] is True
        assert report["summary"]["num_cases"] == 2
        assert report["summary"]["all_cases_passed"] is True
        assert report["aggregates"]["hybrid_grab"]["output_target_cosine_mean"]["mean"] > report["aggregates"]["no_op"]["output_target_cosine_mean"]["mean"]


def test_run_torch_downstream_hypothesis_on_cs_cases() -> None:
    """The downstream hypothesis harness should compare CSGRAB against softmax routing."""

    config = _runner_config()

    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
        temp_path = Path(temp_dir)
        config_path = temp_path / "config.json"
        inputs_path = temp_path / "routing_case.json"
        config_path.write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")

        inputs, _ = build_demo_inputs("cs", config, seed=19, batch_size=5, seq_len=4)
        inputs_path.write_text(json.dumps(metrics_to_python(inputs), indent=2), encoding="utf-8")

        manifest = {
            "module": "cs",
            "config_path": str(config_path),
            "primary_metric": "target_accuracy_mean",
            "baseline_variant": "softmax_baseline",
            "goal": "maximize",
            "cases": [{"name": "routing_eval", "inputs_path": str(inputs_path), "metadata": {}}],
            "metadata": {"task_name": "routing_eval"},
        }
        report = run_torch_downstream_hypothesis(manifest)
        markdown = render_downstream_hypothesis_markdown(report)

        assert report["hypothesis"]["primary_metric"] == "target_accuracy_mean"
        assert report["hypothesis"]["baseline_variant"] == "softmax_baseline"
        assert report["hypothesis"]["passed"] is True
        assert report["aggregates"]["cs_grab"]["target_accuracy_mean"]["mean"] > report["aggregates"]["softmax_baseline"]["target_accuracy_mean"]["mean"]
        assert "# GRAB Downstream Hypothesis Report" in markdown
        assert "softmax_baseline" in markdown


def test_run_torch_downstream_hypothesis_prefers_class_nll_when_available() -> None:
    """Default downstream comparisons should use class NLL against softmax retrieval for retrieval modules."""

    config = _runner_config()

    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
        temp_path = Path(temp_dir)
        config_path = temp_path / "config.yaml"
        inputs_path = temp_path / "hybrid_case.json"
        config_path.write_text(yaml.safe_dump(config.to_dict(), sort_keys=True), encoding="utf-8")

        inputs, _ = build_demo_inputs("hybrid", config, seed=29, batch_size=4, seq_len=3)
        inputs_path.write_text(json.dumps(metrics_to_python(inputs), indent=2), encoding="utf-8")

        manifest = {
            "module": "hybrid",
            "config_path": str(config_path),
            "cases": [{"name": "validation", "inputs_path": str(inputs_path)}],
        }
        report = run_torch_downstream_hypothesis(manifest)

        assert report["hypothesis"]["primary_metric"] == "class_nll_mean"
        assert report["hypothesis"]["baseline_variant"] == "softmax_retrieval"
        assert report["hypothesis"]["goal"] == "minimize"
        assert "class_nll_mean" in report["aggregates"]["hybrid_grab"]
        assert "class_nll_mean" in report["aggregates"]["softmax_retrieval"]


def test_load_torch_downstream_manifest_rejects_invalid_module() -> None:
    """Invalid manifest modules should raise a clear error."""

    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
        manifest_path = Path(temp_dir) / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "module": "invalid",
                    "config_path": "config.yaml",
                    "cases": [{"inputs_path": "case.json"}],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="manifest module must be one of"):
            load_torch_downstream_manifest(manifest_path)
