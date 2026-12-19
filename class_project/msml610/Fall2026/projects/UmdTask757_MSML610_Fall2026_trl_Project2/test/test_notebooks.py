import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run_notebook(name, tmp_path, timeout):
    if shutil.which("jupyter") is None:
        pytest.skip("jupyter is not installed")
    cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
           "--execute", f"--ExecutePreprocessor.timeout={timeout}",
           "--output-dir", str(tmp_path), str(ROOT / name)]
    subprocess.run(cmd, check=True, cwd=ROOT)
    nb = json.loads((tmp_path / name).read_text())
    errors = [o for c in nb["cells"] if c["cell_type"] == "code"
              for o in c.get("outputs", []) if o.get("output_type") == "error"]
    assert errors == []
    return nb


def test_example_notebook_runs(tmp_path):
    nb = run_notebook("trl.example.ipynb", tmp_path, 600)
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code
    assert all(c.get("execution_count") for c in code if c["source"])


@pytest.mark.slow
def test_api_notebook_runs(tmp_path):
    run_notebook("trl.API.ipynb", tmp_path, 1800)
