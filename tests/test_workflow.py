import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from spyvol.experiment import prepare, validate, evaluate


def fixture_dataset(tmp_path):
    """Synthetic integration fixture, explicitly separate from real SPY files."""
    rng = np.random.default_rng(441)
    dates = pd.bdate_range("2016-01-01", "2020-12-31")
    close = 100 * np.exp(np.cumsum(rng.normal(0, .01, len(dates))))
    body = {"chart": {"result": [{"meta": {"symbol": "SPY"},
        "timestamp": (dates.tz_localize("America/New_York").tz_convert("UTC").asi8 // 10**9).tolist(),
        "indicators": {"quote": [{"open": close.tolist(), "close": close.tolist(),
            "high": (close * 1.02).tolist(), "low": (close * .98).tolist(),
            "volume": [1000000] * len(dates)}],
            "adjclose": [{"adjclose": close.tolist()}]}}]}}
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps(body))
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
        "url": "synthetic-fixture-not-market-data", "downloaded_at_utc": "fixture"}))
    cfg = {"symbol": "SPY", "start": "2016-01-01", "end_exclusive": "2021-01-01",
        "validation_start": "2018-01-01", "test_start": "2020-01-01",
        "horizon": 5, "annualization": 252, "seed": 441,
        "logistic_C": [1.0], "logistic_class_weight": [None],
        "forest_trees": 10, "forest_depth": [4], "forest_min_leaf": [10]}
    dst = tmp_path / "prepared"
    prepare(raw, receipt, dst, cfg)
    return raw, receipt, dst, cfg


def test_prepare_preserves_provenance_and_exports_purged_labels(tmp_path):
    raw, _, dst, _ = fixture_dataset(tmp_path)
    m = json.loads((dst / "manifest.json").read_text())
    assert m["source"]["sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    train = pd.read_csv(dst / "train.csv")
    val = pd.read_csv(dst / "validation.csv")
    assert train.target_end.max() < "2018-01-01"
    assert val.target_end.max() < "2020-01-01"
    assert set(train.label) == {0, 1, 2}
    assert m["splits"]["test"]["rows"] > 0
    assert "class_counts" not in m["splits"]["test"]


def test_validation_does_not_read_test_and_final_eval_is_one_time(tmp_path):
    _, _, dst, _ = fixture_dataset(tmp_path)
    test_path = dst / "test.csv"
    saved = test_path.read_bytes()
    test_path.unlink()  # Validation must succeed with test physically unavailable.
    run = tmp_path / "run"
    validate(dst, run)
    summary = json.loads((run / "selection.json").read_text())
    assert len(summary["selected"]) == 6  # two baselines + 2 models x 2 feature sets
    assert not (run / "final_test").exists()
    assert (run / "validation_candidates.csv").exists()
    test_path.write_bytes(saved)
    evaluate(dst, run)
    metrics = pd.read_csv(run / "final_test" / "metrics.csv")
    assert len(metrics) == 6
    assert metrics.macro_f1.between(0, 1).all()
    with pytest.raises(FileExistsError): evaluate(dst, run)


def test_changed_training_data_is_rejected(tmp_path):
    _, _, dst, _ = fixture_dataset(tmp_path)
    with (dst / "train.csv").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="hash"):
        validate(dst, tmp_path / "run")


def test_changed_test_data_is_rejected_before_evaluation(tmp_path):
    _, _, dst, _ = fixture_dataset(tmp_path)
    run = tmp_path / "run"
    validate(dst, run)
    with (dst / "test.csv").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="hash"):
        evaluate(dst, run)
    assert not (run / "final_test").exists()


def test_receipt_hash_mismatch_rejects_prepare(tmp_path):
    raw, receipt, _, cfg = fixture_dataset(tmp_path)
    receipt.write_text(json.dumps({"sha256": "incorrect"}))
    with pytest.raises(ValueError, match="hash"):
        prepare(raw, receipt, tmp_path / "invalid", cfg)
