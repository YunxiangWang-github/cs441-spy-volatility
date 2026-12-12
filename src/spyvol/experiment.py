"""Offline preparation, validation-only model selection and locked final evaluation."""

import hashlib
import importlib.metadata
import itertools
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import parse_chart
from .dataset import ALL_FEATURES, PRICE_FEATURES, build_frame, fit_thresholds, label_values, split_frame

CLASS_NAMES = ["low", "medium", "high"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hash():
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def environment():
    return {"python": platform.python_version(), **{
        k: importlib.metadata.version(k) for k in
        ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib"]}}


def scores(y_true, y_pred):
    recalls = recall_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            **{f"recall_{name}": float(v) for name, v in zip(CLASS_NAMES, recalls)}}


def check_hash(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"File hash mismatch: {path}")


def read_split(dataset_dir, name, manifest):
    p = Path(dataset_dir) / f"{name}.csv"
    check_hash(p, manifest["files"][p.name])
    return pd.read_csv(p, index_col="date", parse_dates=["date", "target_end"])


def predict(bundle, frame):
    if bundle["kind"] == "majority":
        return np.full(len(frame), bundle["class"], dtype=int)
    if bundle["kind"] == "persistence":
        return label_values(frame["vol_5"], bundle["thresholds"])
    return bundle["model"].predict(frame[bundle["columns"]])


def prepare(raw_path, receipt_path, output_dir, config):
    raw_path, output_dir = Path(raw_path), Path(output_dir)
    receipt = load_json(receipt_path)
    check_hash(raw_path, receipt["sha256"])
    if config["symbol"] != "SPY":
        raise ValueError("Only the approved SPY task is implemented")
    prices = parse_chart(load_json(raw_path))
    prices = prices.loc[(prices.index >= config["start"]) &
                        (prices.index < config["end_exclusive"])]
    frame = build_frame(prices, config["horizon"], config["annualization"])
    splits = split_frame(frame, config)
    thresholds = fit_thresholds(splits["train"])
    output_dir.mkdir(parents=True, exist_ok=False)
    prices.to_csv(output_dir / "prices.csv", float_format="%.15g")
    metadata = {}
    for name, split in splits.items():
        split["label"] = label_values(split["future_vol"], thresholds)
        split.to_csv(output_dir / f"{name}.csv", float_format="%.15g")
        metadata[name] = {"rows": len(split), "first_origin": str(split.index.min().date()),
                          "last_origin": str(split.index.max().date()),
                          "last_label_end": str(split.target_end.max().date())}
        if name != "test":
            metadata[name]["class_counts"] = {
                CLASS_NAMES[k]: int((split.label == k).sum()) for k in range(3)}
    quality = {"observations": len(prices), "first_date": str(prices.index.min().date()),
               "last_date": str(prices.index.max().date()), "null_cells": int(prices.isna().sum().sum()),
               "duplicate_dates": int(prices.index.duplicated().sum()),
               "max_calendar_gap_days": int(prices.index.to_series().diff().dt.days.max()),
               "full_exchange_calendar_crosscheck": False,
               "warmup_rows_excluded": int(frame[ALL_FEATURES].isna().any(axis=1).sum()),
               "incomplete_label_rows": int(frame.future_vol.isna().sum()),
               "boundary_purge_rows": len(frame.dropna()) - sum(len(s) for s in splits.values())}
    manifest = {"config": config, "source": receipt, "quality": quality,
                "target": "sqrt(252 * mean(next 5 adjusted-close log returns squared))",
                "thresholds": thresholds, "class_names": CLASS_NAMES,
                "features": {"price_only": PRICE_FEATURES, "all": ALL_FEATURES},
                "splits": metadata, "files": {p.name: sha256(p) for p in output_dir.glob("*.csv")},
                "test_status": "sealed: no test performance evaluated"}
    save_json(output_dir / "manifest.json", manifest)
    print(json.dumps({"stage": "prepare", "quality": quality, "splits": metadata}, indent=2), flush=True)
    return manifest


def validate(dataset_dir, run_dir):
    dataset_dir, run_dir = Path(dataset_dir), Path(run_dir)
    manifest = load_json(dataset_dir / "manifest.json")
    train = read_split(dataset_dir, "train", manifest)
    val = read_split(dataset_dir, "validation", manifest)
    cfg = manifest["config"]
    run_dir.mkdir(parents=True, exist_ok=False)
    models_dir = run_dir / "models"
    models_dir.mkdir()
    candidates, selected, predictions, metric_rows = [], {}, {}, []
    y_train, y_val = train.label, val.label

    def record_selected(name, bundle, params):
        prediction = predict(bundle, val)
        model_path = models_dir / f"{name}.joblib"
        joblib.dump(bundle, model_path)
        result = scores(y_val, prediction)
        selected[name] = {"model_file": str(model_path.relative_to(run_dir)),
                          "sha256": sha256(model_path), "params": params, "validation": result}
        predictions[name] = prediction
        metric_rows.append({"name": name, **result})

    record_selected("majority", {"kind": "majority", "class": int(y_train.mode().iloc[0])}, {})
    record_selected("persistence", {"kind": "persistence", "thresholds": manifest["thresholds"]}, {})
    for feature_set, columns in [("price_only", PRICE_FEATURES), ("all", ALL_FEATURES)]:
        for family in ["logistic", "forest"]:
            best_score, best_bundle, best_params = -1., None, None
            if family == "logistic":
                grid = [{"C": c, "class_weight": w} for c, w in
                        itertools.product(cfg["logistic_C"], cfg["logistic_class_weight"])]
            else:
                grid = [{"max_depth": depth, "min_samples_leaf": leaf} for depth, leaf in
                        itertools.product(cfg["forest_depth"], cfg["forest_min_leaf"])]
            for params in grid:
                if family == "logistic":
                    model = make_pipeline(StandardScaler(), LogisticRegression(
                        **params, max_iter=3000, random_state=cfg["seed"]))
                else:
                    model = RandomForestClassifier(**params, n_estimators=cfg["forest_trees"],
                        class_weight="balanced_subsample", max_features="sqrt",
                        random_state=cfg["seed"], n_jobs=2)
                model.fit(train[columns], y_train)
                result = scores(y_val, model.predict(val[columns]))
                candidates.append({"family": family, "features": feature_set,
                                   "params": json.dumps(params, sort_keys=True), **result})
                if result["macro_f1"] > best_score:
                    best_score, best_params = result["macro_f1"], params
                    best_bundle = {"kind": family, "columns": columns, "model": model}
            name = f"{family}_{feature_set}"
            record_selected(name, best_bundle, best_params)
            print(f"validation: {name}, macro F1={best_score:.4f}, params={best_params}", flush=True)
    pd.DataFrame(candidates).to_csv(run_dir / "validation_candidates.csv", index=False)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(run_dir / "validation_metrics.csv", index=False)
    prediction_frame = val[["label", "future_vol", "vol_5"]].copy()
    for name, prediction in predictions.items():
        prediction_frame[name] = prediction
    prediction_frame.to_csv(run_dir / "validation_predictions.csv")
    yearly = [{"year": int(year), "name": name, "n": int((val.index.year == year).sum()),
               **scores(y_val[val.index.year == year], pred[val.index.year == year])}
              for year in sorted(set(val.index.year)) for name, pred in predictions.items()]
    pd.DataFrame(yearly).to_csv(run_dir / "validation_by_year.csv", index=False)
    winner = max(selected, key=lambda name: selected[name]["validation"]["macro_f1"])
    save_json(run_dir / "selection.json", {"selection_metric": "validation macro_f1",
        "winner": winner, "selected": selected, "training_refit": False,
        "test_status": "not evaluated", "environment": environment()})
    plot_metrics(metrics, run_dir / "validation_metrics.png", "Validation only: 2019–2023")
    plot_confusions(y_val, predictions, run_dir / "validation_confusions.png", "Validation")
    save_json(run_dir / "validation_receipt.json", {"created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_manifest_sha256": sha256(dataset_dir / "manifest.json"),
        "selection_sha256": sha256(run_dir / "selection.json"), "code_sha256": code_hash(),
        "stage": "validation only", "test_metrics_computed": False})
    return selected


def evaluate(dataset_dir, run_dir):
    dataset_dir, run_dir = Path(dataset_dir), Path(run_dir)
    output = run_dir / "final_test"
    if output.exists():
        raise FileExistsError("Final test already attempted for this run; do not tune on test results")
    receipt = load_json(run_dir / "validation_receipt.json")
    check_hash(dataset_dir / "manifest.json", receipt["dataset_manifest_sha256"])
    check_hash(run_dir / "selection.json", receipt["selection_sha256"])
    if code_hash() != receipt["code_sha256"]:
        raise ValueError("Code hash changed since validation; create a fresh validation run")
    manifest = load_json(dataset_dir / "manifest.json")
    for name in ["train", "validation"]:
        check_hash(dataset_dir / f"{name}.csv", manifest["files"][f"{name}.csv"])
    test = read_split(dataset_dir, "test", manifest)
    selection = load_json(run_dir / "selection.json")
    predictions = {}
    for name, entry in selection["selected"].items():
        path = run_dir / entry["model_file"]
        check_hash(path, entry["sha256"])
        # Only load locally trained artifacts; joblib files from others can execute code.
        predictions[name] = predict(joblib.load(path), test)
    output.mkdir()
    save_json(output / "receipt.json", {"status": "in_progress",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation_receipt_sha256": sha256(run_dir / "validation_receipt.json")})
    metrics = pd.DataFrame([{"name": name, **scores(test.label, pred)} for name, pred in predictions.items()])
    metrics.to_csv(output / "metrics.csv", index=False)
    result = test[["label", "future_vol", "vol_5"]].copy()
    for name, pred in predictions.items():
        result[name] = pred
    result.to_csv(output / "predictions.csv")
    plot_metrics(metrics, output / "metrics.png", "Final test: models fixed by validation")
    plot_confusions(test.label, predictions, output / "confusions.png", "Final test")
    save_json(output / "receipt.json", {"status": "complete",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation_receipt_sha256": sha256(run_dir / "validation_receipt.json"),
        "test_csv_sha256": sha256(dataset_dir / "test.csv"),
        "outputs": {p.name: sha256(p) for p in output.iterdir() if p.name != "receipt.json"},
        "preselected_winner": selection["winner"]})
    print(metrics.to_string(index=False), flush=True)
    return metrics


def plot_metrics(metrics, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    metrics.set_index("name")[["macro_f1", "balanced_accuracy", "recall_high"]].plot.bar(ax=ax)
    ax.set(title=title, ylim=(0, 1), ylabel="Score", xlabel="")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(["Macro F1", "Balanced accuracy", "High-volatility recall"], fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_confusions(y, predictions, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    fig.suptitle(f"{title}: row-normalized confusion matrices")
    for ax, (name, pred) in zip(axes.flat, predictions.items()):
        cm = confusion_matrix(y, pred, labels=[0, 1, 2], normalize="true")
        ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
        ax.set(title=name, xticks=range(3), yticks=range(3),
               xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
               xlabel="Predicted", ylabel="Actual")
        for i, j in itertools.product(range(3), repeat=2):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > .5 else "black")
    fig.savefig(path, dpi=150)
    plt.close(fig)
