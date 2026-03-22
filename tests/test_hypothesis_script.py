from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMP_ROOT = REPO_ROOT / ".pytest_tmp"
TEMP_ROOT.mkdir(exist_ok=True)


def test_hypothesis_script_emits_json_and_markdown_reports() -> None:
    """The hypothesis script should emit machine-readable and Markdown reports."""

    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
        output_json = Path(temp_dir) / "hypothesis.json"
        output_markdown = Path(temp_dir) / "hypothesis.md"
        script_path = REPO_ROOT / "scripts" / "run_grab_hypothesis.py"
        command = [
            sys.executable,
            str(script_path),
            "--seeds",
            "404,405",
            "--retrieval-batch-size",
            "16",
            "--routing-batch-size",
            "4",
            "--routing-seq-len",
            "5",
            "--hidden-dim",
            "8",
            "--num-memories",
            "9",
            "--warmup",
            "0",
            "--repeats",
            "1",
            "--recurrence-depths",
            "1,2",
            "--multi-head-choices",
            "1,2",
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
        assert payload["metadata"]["demo"] == "run_grab_hypothesis"
        assert payload["metrics"]["summary"]["all_primary_hypotheses_passed"] is True
        assert "hypotheses" in payload["metrics"]
        assert "retrieval" in payload["metrics"]
        assert "routing" in payload["metrics"]
        assert "# GRAB Hypothesis Report" in markdown
        assert "Saved JSON hypothesis report" in result.stdout
        assert "Saved Markdown hypothesis report" in result.stdout
