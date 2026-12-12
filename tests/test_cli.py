import json
import os
import subprocess
import sys
from pathlib import Path

from test_workflow import fixture_dataset


def test_cli_prepare_creates_dataset_and_refuses_overwrite(tmp_path):
    raw, receipt, _, cfg = fixture_dataset(tmp_path)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg))
    out = tmp_path / "cli_data"
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    command = [sys.executable, "-m", "spyvol", "prepare", "--source", str(raw),
        "--receipt", str(receipt), "--config", str(config_path), "--output", str(out)]
    result = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (out / "manifest.json").is_file()
    assert (out / "test.csv").is_file()
    again = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
    assert again.returncode != 0
