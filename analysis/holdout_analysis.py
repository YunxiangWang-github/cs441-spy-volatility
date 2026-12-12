"""Descriptive post-test analysis of frozen predictions; never train or select models."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spyvol.experiment import scores, save_json, sha256

PRIMARY = "forest_price_only"
COMPARATORS = ["persistence", "logistic_price_only"]


def moving_block_indices(n, block_length, reps, seed):
    if not all(isinstance(x, (int, np.integer)) for x in [n, block_length, reps]):
        raise ValueError("Integer lengths required")
    if n < 1 or not 1 <= block_length <= n or reps < 1:
        raise ValueError("Invalid block length or replicate count")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block_length + 1, size=(reps, int(np.ceil(n / block_length))))
    return (starts[:, :, None] + np.arange(block_length)).reshape(reps, -1)[:, :n]


def bootstrap_f1(y, predictions, block_length=20, reps=2000, seed=441):
    y = np.asarray(y)
    if y.ndim != 1 or not np.isin(y, [0, 1, 2]).all():
        raise ValueError("Labels must be a one-dimensional array of classes 0,1,2")
    index = moving_block_indices(len(y), block_length, reps, seed)
    result = {}
    for name, pred in predictions.items():
        pred = np.asarray(pred)
        if pred.shape != y.shape or not np.isin(pred, [0, 1, 2]).all():
            raise ValueError("Predictions must match labels")
        codes = (y[index] * 3 + pred[index] + 9 * np.arange(reps)[:, None]).astype(int)
        cm = np.bincount(codes.ravel(), minlength=reps * 9).reshape(reps, 3, 3)
        denom = cm.sum(axis=1) + cm.sum(axis=2)
        tp = np.diagonal(cm, axis1=1, axis2=2)
        f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom != 0)
        result[name] = f1.mean(axis=1)
    return result


def analyze(run_dir, output_dir):
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    receipt = json.loads((run_dir / "final_test/receipt.json").read_text())
    if receipt["status"] != "complete":
        raise ValueError("Final test did not complete")
    prediction_path = run_dir / "final_test/predictions.csv"
    if sha256(prediction_path) != receipt["outputs"]["predictions.csv"]:
        raise ValueError("Frozen prediction hash mismatch")
    frame = pd.read_csv(prediction_path, index_col="date", parse_dates=True)
    selection = json.loads((run_dir / "selection.json").read_text())
    names = list(selection["selected"])
    assert selection["winner"] == PRIMARY
    y = frame.label.to_numpy(dtype=int)
    predictions = {name: frame[name].to_numpy(dtype=int) for name in names}
    output_dir.mkdir(parents=True, exist_ok=False)
    model_rows, delta_rows = [], []
    for length in [20, 10, 40]:
        draws = bootstrap_f1(y, predictions, length, 2000, 441)
        for name, values in draws.items():
            lo, hi = np.quantile(values, [.025, .975])
            model_rows.append({"block_length": length, "name": name,
                "macro_f1": float(f1_score(y, predictions[name], average="macro")),
                "ci_low": float(lo), "ci_high": float(hi)})
        for comparator in COMPARATORS:
            delta = draws[PRIMARY] - draws[comparator]
            lo, hi = np.quantile(delta, [.025, .975])
            delta_rows.append({"block_length": length, "primary": PRIMARY,
                "comparator": comparator,
                "observed_difference": float(f1_score(y, predictions[PRIMARY], average="macro") -
                                             f1_score(y, predictions[comparator], average="macro")),
                "ci_low": float(lo), "ci_high": float(hi)})
    pd.DataFrame(model_rows).to_csv(output_dir / "bootstrap_model_intervals.csv", index=False)
    pd.DataFrame(delta_rows).to_csv(output_dir / "bootstrap_paired_differences.csv", index=False)
    yearly = []
    for year in sorted(frame.index.year.unique()):
        mask = frame.index.year == year
        for name in names:
            yearly.append({"year": int(year), "name": name, "n": int(mask.sum()),
                           **scores(y[mask], predictions[name][mask])})
    pd.DataFrame(yearly).to_csv(output_dir / "test_by_year.csv", index=False)
    report = classification_report(y, predictions[PRIMARY], labels=[0, 1, 2],
        target_names=["low", "medium", "high"], output_dict=True, zero_division=0)
    cm = confusion_matrix(y, predictions[PRIMARY], labels=[0, 1, 2])
    save_json(output_dir / "primary_classification.json", report)
    pd.DataFrame(cm, index=["low", "medium", "high"],
                 columns=["low", "medium", "high"]).to_csv(output_dir / "primary_confusion_counts.csv")
    errors = frame[frame.label != frame[PRIMARY]].copy()
    errors["class_distance"] = (errors.label - errors[PRIMARY]).abs()
    errors.sort_values(["class_distance", "future_vol"], ascending=[False, False]).to_csv(
        output_dir / "errors_ranked.csv")
    examples = errors.sort_values(["class_distance", "future_vol"], ascending=[False, False]).head(8)
    examples.to_csv(output_dir / "illustrative_errors.csv")
    summary = {"n": len(frame), "primary_model": PRIMARY,
        "test_class_counts": {k: int((y == i).sum()) for i, k in enumerate(["low", "medium", "high"])},
        "primary_correct": int((y == predictions[PRIMARY]).sum()),
        "primary_errors": len(errors), "extreme_errors": int((errors.class_distance == 2).sum()),
        "primary_macro_f1": float(f1_score(y, predictions[PRIMARY], average="macro")),
        "bootstrap": {"reps": 2000, "seed": 441, "primary_block": 20, "sensitivity_blocks": [10, 40],
            "interpretation": "Paired percentile intervals conditional on fitted models and observed period; approximate under dependence and regime shifts, not an unconditional forecast guarantee."},
        "primary_ci": next(r for r in model_rows if r["block_length"] == 20 and r["name"] == PRIMARY),
        "primary_comparisons": [r for r in delta_rows if r["block_length"] == 20]}
    save_json(output_dir / "summary.json", summary)
    figures(frame, names, output_dir, run_dir)
    save_json(output_dir / "analysis_receipt.json", {"frozen_test_receipt_sha256": sha256(run_dir / "final_test/receipt.json"),
        "predictions_sha256": sha256(prediction_path), "analysis_script_sha256": sha256(__file__),
        "selection_unchanged": selection["winner"], "models_retrained": False,
        "files": {p.name: sha256(p) for p in output_dir.iterdir() if p.is_file()}})
    print(json.dumps(summary, indent=2))


def figures(frame, names, out, run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"majority": "Majority", "persistence": "Persistence",
        "logistic_price_only": "LR: price", "forest_price_only": "RF: price*",
        "logistic_all": "LR: all", "forest_all": "RF: all"}
    val = pd.read_csv(run / "validation_metrics.csv").set_index("name")
    test = pd.read_csv(run / "final_test/metrics.csv").set_index("name")
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    x = np.arange(len(names))
    ax.bar(x - .18, val.loc[names].macro_f1, width=.36, label="Validation 2019–2023", color="#91a8c6")
    ax.bar(x + .18, test.loc[names].macro_f1, width=.36, label="Test 2024–2025", color="#244971")
    ax.set(xticks=x, xticklabels=[labels[n] for n in names], ylabel="Macro F1", ylim=(0, .75),
        title="Temporal holdout: * marks the model selected before testing")
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(out / "validation_test_f1.png", dpi=200); plt.close(fig)
    cm = confusion_matrix(frame.label, frame[PRIMARY], labels=[0, 1, 2])
    rates = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.7, 4.4), layout="constrained")
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    ax.set(xticks=range(3), yticks=range(3), xticklabels=["Low", "Medium", "High"],
        yticklabels=["Low", "Medium", "High"], xlabel="Predicted class", ylabel="Actual class",
        title="Preselected RF: 497 independent-period test origins")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i,j]}\n({rates[i,j]:.1%})", ha="center", va="center",
                color="white" if rates[i,j] > .5 else "black")
    fig.savefig(out / "primary_confusion.png", dpi=200); plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, layout="constrained")
    axes[0].plot(frame.index, frame.future_vol * 100, color="#244971", lw=1)
    axes[0].plot(frame.index, frame.vol_5 * 100, color="#b47945", lw=.8, alpha=.8)
    axes[0].set(ylabel="Annualized RMS vol (%)", title="Test timeline: overlapping five-session outcomes")
    axes[0].legend(["Next five sessions (outcome)", "Previous five sessions (known at origin)"], fontsize=8)
    axes[1].step(frame.index, frame.label, where="post", lw=1.1, color="#244971", label="Actual")
    axes[1].scatter(frame.index, frame[PRIMARY], s=7, alpha=.45, color="#b47945", label="Preselected RF")
    axes[1].set(yticks=[0,1,2], yticklabels=["Low", "Medium", "High"], ylabel="Class")
    axes[1].legend(loc="upper left", fontsize=8)
    fig.savefig(out / "test_timeline.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default=str(ROOT / "runs/validation_v1"))
    p.add_argument("--output", default=str(ROOT / "results/holdout_analysis"))
    args = p.parse_args()
    analyze(args.run, args.output)
