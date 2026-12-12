"""Causal trailing features, forward targets and purged chronological splits."""

import numpy as np
import pandas as pd

from .data import validate_prices

PRICE_FEATURES = ["return_1", "return_5", "return_20", "vol_5", "vol_10",
                  "vol_20", "vol_60", "ma_gap_5", "ma_gap_20", "ma_gap_60",
                  "drawdown_20"]
ALL_FEATURES = PRICE_FEATURES + ["range_1", "range_5", "volume_change_1",
                                  "volume_ratio_5", "volume_ratio_20"]


def build_frame(prices, horizon=5, annualization=252):
    validate_prices(prices)
    if horizon != 5 or annualization != 252:
        raise ValueError("This experiment fixes five sessions and 252 annualization")
    a = prices["adj_close"]
    r = np.log(a).diff()
    f = pd.DataFrame(index=prices.index)
    for window in [1, 5, 20]:
        f[f"return_{window}"] = np.log(a / a.shift(window))
    for window in [5, 10, 20, 60]:
        f[f"vol_{window}"] = np.sqrt(annualization * r.pow(2).rolling(window).mean())
    for window in [5, 20, 60]:
        f[f"ma_gap_{window}"] = a / a.rolling(window).mean() - 1
    f["drawdown_20"] = a / a.rolling(20).max() - 1
    f["range_1"] = (prices["high"] - prices["low"]) / prices["close"]
    f["range_5"] = f["range_1"].rolling(5).mean()
    v = prices["volume"]
    f["volume_change_1"] = v.pct_change(fill_method=None)
    for window in [5, 20]:
        f[f"volume_ratio_{window}"] = v / v.rolling(window).mean() - 1
    future_squares = pd.concat([r.shift(-k).pow(2) for k in range(1, horizon + 1)], axis=1)
    f["future_vol"] = np.sqrt(annualization * future_squares.mean(axis=1, skipna=False))
    f["target_end"] = pd.Series(prices.index, index=prices.index).shift(-horizon)
    return f


def split_frame(frame, config):
    val_start = pd.Timestamp(config["validation_start"])
    test_start = pd.Timestamp(config["test_start"])
    if val_start >= test_start:
        raise ValueError("Validation must precede test")
    eligible = frame.dropna(subset=ALL_FEATURES + ["future_vol", "target_end"])
    if not np.isfinite(eligible[ALL_FEATURES + ["future_vol"]].to_numpy()).all():
        raise ValueError("Non-finite features or labels")
    splits = {
        "train": eligible[(eligible.index < val_start) & (eligible["target_end"] < val_start)].copy(),
        "validation": eligible[(eligible.index >= val_start) & (eligible.index < test_start) &
                               (eligible["target_end"] < test_start)].copy(),
        "test": eligible[eligible.index >= test_start].copy(),
    }
    if any(s.empty for s in splits.values()):
        raise ValueError("A chronological split has no complete examples")
    return splits


def fit_thresholds(train):
    values = np.asarray(train["future_vol"], dtype=float)
    if len(values) < 3 or not np.isfinite(values).all():
        raise ValueError("Need finite training targets")
    thresholds = np.quantile(values, [1 / 3, 2 / 3]).tolist()
    if thresholds[0] >= thresholds[1]:
        raise ValueError("Training tertiles collapse; cannot define three classes")
    return thresholds


def label_values(values, thresholds):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or len(thresholds) != 2 or not thresholds[0] < thresholds[1]:
        raise ValueError("Need finite targets and two ordered thresholds")
    return np.searchsorted(thresholds, values, side="right")
