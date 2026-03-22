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
    load_grab_config_file,
    load_torch_experiment_inputs,
    render_experiment_markdown,
    run_torch_experiment,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
TEMP_ROOT = REPO_ROOT / ".pytest_tmp"
TEMP_ROOT.mkdir(exist_ok=True)


def _runner_config() -> GRABConfig:
    """Create a small torch-first runner config for tests."""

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


@pytest.mark.parametrize("suffix", [".json", ".yaml"])
def test_load_grab_config_file_supports_json_and_yaml(suffix: str) -> None:
    """Runner config loading should accept both JSON and YAML mappings."""

    config = _runner_config()
    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
        path = Path(temp_dir) / f"config{suffix}"
        if suffix == ".json":
            path.write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
        else:
            path.write_text(yaml.safe_dump(config.to_dict(), sort_keys=True), encoding="utf-8")

        loaded = load_grab_config_file(path)

        assert loaded == config


@pytest.mark.parametrize("module_name", ["hs", "cs", "hybrid"])
def test_run_torch_experiment_supports_all_modules_on_demo_inputs(module_name: str) -> None:
    """The runner should execute every torch module on built-in demo inputs."""

    config = _runner_config()
    inputs, metadata = build_demo_inputs(
        module_name,
        config,
        seed=11,
        batch_size=6,
        seq_len=4,
    )

    report = run_torch_experiment(module_name, config, inputs, input_metadata=metadata)

    assert report["module"] == module_name
    assert report["input_metadata"]["source"] == "demo"
    assert "summary" in report
    assert "outputs" in report
    assert "module_metrics" in report

    if module_name == "hs":
        assert report["summary"]["hidden_shape"] == [6, 4, 8]
        assert report["summary"]["target_cosine_gain"] > 0.1
        assert "class_nll_mean" in report["summary"]
    elif module_name == "cs":
        assert report["summary"]["coeff_shape"] == [6, 4, 9]
        assert report["summary"]["target_mass_mean"] > 0.7
        assert "class_nll_mean" in report["summary"]
    else:
        assert report["summary"]["hidden_shape"] == [6, 4, 8]
        assert report["summary"]["coeff_shape"] == [6, 4, 9]
        assert report["summary"]["target_cosine_gain"] > 0.1
        assert report["summary"]["target_mass_mean"] > 0.9
        assert "class_nll_mean" in report["summary"]


def test_load_torch_experiment_inputs_supports_custom_file_inputs() -> None:
    """Custom input files should load into tensors and run through the selected module."""

    config = GRABConfig(hidden_dim=8, num_memories=3, num_steps=2, eta=1.0, lambda_base=1.0, tau=0.25)
    payload = {
        "base_logits": [[0.05, -0.02, -0.01], [0.01, 0.02, -0.03]],
        "mark_signal": [[0.8, -0.2, -0.2], [-0.2, 0.8, -0.2]],
        "mask": [True, False],
        "labels": [0, 1],
    }

    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
        path = Path(temp_dir) / "inputs.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        inputs = load_torch_experiment_inputs(path)
        report = run_torch_experiment("cs", config, inputs, input_metadata={"source": "file"})

        assert report["input_summary"]["base_logits_shape"] == [2, 3]
        assert report["summary"]["coeff_shape"] == [2, 3]
        assert report["summary"]["target_mass_mean"] > 0.5


def test_render_experiment_markdown_includes_core_sections() -> None:
    """Rendered experiment Markdown should include module, summary, and config sections."""

    config = _runner_config()
    inputs, metadata = build_demo_inputs("hybrid", config, seed=5, batch_size=4, seq_len=3)
    report = run_torch_experiment("hybrid", config, inputs, input_metadata=metadata)

    markdown = render_experiment_markdown(report)

    assert "# GRAB Experiment Report" in markdown
    assert "Module: `hybrid`" in markdown
    assert "## Summary" in markdown
    assert "## Inputs" in markdown
    assert "## Config" in markdown
