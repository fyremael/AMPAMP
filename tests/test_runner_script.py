from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMP_ROOT = REPO_ROOT / ".pytest_tmp"
TEMP_ROOT.mkdir(exist_ok=True)


def _runner_config_payload() -> dict[str, object]:
    """Create a small runner config payload for subprocess tests."""

    return {
        "hidden_dim": 8,
        "num_memories": 9,
        "num_steps": 2,
        "beta": 8.0,
        "eta": 1.0,
        "lambda_base": 1.0,
        "tau": 0.25,
        "gate_init": 0.5,
        "temperature": 0.35,
        "anchor_mode": "sequence_mean",
        "use_entropy_reg": True,
        "entropy_reg_weight": 0.5,
        "use_load_balance_reg": True,
        "load_balance_reg_weight": 1.0,
        "metrics_top_k": 1,
    }


def test_runner_script_emits_reports_from_yaml_config_and_demo_inputs() -> None:
    """The runner CLI should accept YAML configs and write JSON plus Markdown reports."""

    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
        temp_path = Path(temp_dir)
        config_path = temp_path / "runner_config.yaml"
        output_json = temp_path / "runner_report.json"
        output_markdown = temp_path / "runner_report.md"
        script_path = REPO_ROOT / "scripts" / "run_grab_torch_experiment.py"

        config_path.write_text(
            yaml.safe_dump(_runner_config_payload(), sort_keys=True),
            encoding="utf-8",
        )

        command = [
            sys.executable,
            str(script_path),
            "--module",
            "hybrid",
            "--config",
            str(config_path),
            "--batch-size",
            "4",
            "--seq-len",
            "3",
            "--seed",
            "13",
            "--output-json",
            str(output_json),
            "--output-markdown",
            str(output_markdown),
        ]

        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, result.stderr or result.stdout
        assert output_json.exists()
        assert output_markdown.exists()

        payload = json.loads(output_json.read_text(encoding="utf-8"))
        markdown = output_markdown.read_text(encoding="utf-8")

        assert payload["metadata"]["backend"] == "torch"
        assert payload["metadata"]["demo"] == "run_grab_torch_experiment"
        assert payload["metadata"]["module"] == "hybrid"
        assert payload["metrics"]["module"] == "hybrid"
        assert payload["metrics"]["input_metadata"]["source"] == "demo"
        assert "summary" in payload["metrics"]
        assert "# GRAB Experiment Report" in markdown
        assert "Module: `hybrid`" in markdown
        assert "Saved JSON experiment report" in result.stdout
        assert "Saved Markdown experiment report" in result.stdout


def test_runner_script_accepts_custom_input_file() -> None:
    """The runner CLI should accept explicit JSON inputs instead of demo generation."""

    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
        temp_path = Path(temp_dir)
        config_path = temp_path / "runner_config.json"
        inputs_path = temp_path / "inputs.json"
        output_json = temp_path / "runner_file_report.json"
        script_path = REPO_ROOT / "scripts" / "run_grab_torch_experiment.py"

        config_path.write_text(json.dumps(_runner_config_payload(), indent=2), encoding="utf-8")
        inputs_path.write_text(
            json.dumps(
                {
                    "base_logits": [[0.05, -0.01, -0.02, -0.02, -0.02, -0.02, -0.02, -0.02, -0.02]],
                    "mark_signal": [[1.0, -0.2, -0.2, -0.2, -0.2, -0.2, -0.2, -0.2, -0.2]],
                    "labels": [0],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        command = [
            sys.executable,
            str(script_path),
            "--module",
            "cs",
            "--config",
            str(config_path),
            "--inputs",
            str(inputs_path),
            "--output-json",
            str(output_json),
        ]

        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, result.stderr or result.stdout
        payload = json.loads(output_json.read_text(encoding="utf-8"))

        assert payload["metrics"]["module"] == "cs"
        assert payload["metrics"]["input_metadata"]["source"] == "file"
        assert payload["metrics"]["summary"]["target_mass_mean"] > 0.5
