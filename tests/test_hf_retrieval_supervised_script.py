from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_supervised_retrieval_script_help_smoke() -> None:
    """The supervised retrieval CLI should expose help without importing failures."""

    script_path = REPO_ROOT / "scripts" / "run_grab_hf_retrieval_supervised.py"
    result = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr or result.stdout
    assert "--module" in result.stdout
    assert "--candidate-pool-size" in result.stdout
