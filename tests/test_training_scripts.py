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


@pytest.mark.parametrize(
    ("script_name", "demo_name"),
    [
        ("train_hs_grab_toy.py", "train_hs_grab_toy"),
        ("train_cs_grab_toy.py", "train_cs_grab_toy"),
        ("train_hybrid_grab_toy.py", "train_hybrid_grab_toy"),
    ],
)
def test_training_scripts_emit_json_reports(script_name: str, demo_name: str) -> None:
    """Training scripts should run successfully and emit JSON reports."""

    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
        output_path = Path(temp_dir) / f"{script_name}.json"
        script_path = REPO_ROOT / "scripts" / script_name
        command = [
            sys.executable,
            str(script_path),
            "--steps",
            "4",
            "--train-size",
            "24",
            "--eval-size",
            "24",
            "--output",
            str(output_path),
        ]

        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, result.stderr or result.stdout
        assert output_path.exists()

        payload = json.loads(output_path.read_text(encoding="utf-8"))
        assert payload["metadata"]["backend"] == "torch"
        assert payload["metadata"]["demo"] == demo_name
        assert "history" in payload["metrics"]
        assert "optimizer_history" in payload["metrics"]
        assert "optimizer_summary" in payload["metrics"]
        assert "summary" in payload["metrics"]
