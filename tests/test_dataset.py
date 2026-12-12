import copy

import numpy as np
import pandas as pd
import pytest

from spyvol.data import parse_chart, validate_prices
from spyvol.dataset import (
    ALL_FEATURES, build_frame, fit_thresholds, label_values, split_frame,
)


def prices(n=150, start="2018-09-01"):
    # Synthetic fixtures exercise code only; never project experiment evidence.
    i = pd.bdate_range(start, periods=n, name="date")
    close = 100 * np.exp(np.cumsum(0.002 + 0.01 * np.sin(np.arange(n))))
    return pd.DataFrame({"open": close, "high": close * 1.02,
                         "low": close * 0.98, "close": close,
                         "adj_close": close * 0.9,
                         "volume": 1000 + np.arange(n)}, index=i)


def test_next_five_returns_not_current_return_and_tail_unavailable():
    p = prices(80)
    # At origin 64, next five log returns are .01, .02, .03, .04, .05.
    p.iloc[64:, p.columns.get_loc("adj_close")] = 100 * np.exp(
        np.r_[0, np.cumsum([.01, .02, .03, .04, .05] + [0.001] * 10)])
    f = build_frame(p)
    assert f.loc[p.index[64], "future_vol"] == pytest.approx(np.sqrt(.2772))
    assert f.loc[p.index[64], "target_end"] == p.index[69]
    assert f["future_vol"].iloc[-5:].isna().all()
    assert f["future_vol"].iloc[-6:].notna().sum() == 1


def test_future_changes_cannot_change_past_features():
    p = prices()
    f = build_frame(p)
    changed = p.copy()
    changed.iloc[100:, :5] *= 2
    changed.iloc[100:, 5] *= 3
    g = build_frame(changed)
    pd.testing.assert_frame_equal(f.loc[:p.index[99], ALL_FEATURES],
                                  g.loc[:p.index[99], ALL_FEATURES])
    assert f.loc[p.index[98], "future_vol"] != g.loc[p.index[98], "future_vol"]


def test_splits_purge_labels_that_reach_next_period():
    f = build_frame(prices(300, "2018-01-01"))
    cfg = {"validation_start": "2018-08-01", "test_start": "2018-12-01"}
    s = split_frame(f, cfg)
    assert s["train"]["target_end"].max() < pd.Timestamp("2018-08-01")
    assert s["validation"]["target_end"].max() < pd.Timestamp("2018-12-01")
    assert s["test"].index.min() >= pd.Timestamp("2018-12-01")
    assert s["train"].index.max() < s["validation"].index.min()
    assert sum(len(v) for v in s.values()) == 225  # 300 - 60 lookback - 5 tail - 10 purge


def test_fixed_training_tertiles_and_threshold_ties():
    train = pd.DataFrame({"future_vol": [0., 1., 2., 3., 4., 5., 6.]})
    thresholds = fit_thresholds(train)
    assert thresholds == pytest.approx([2., 4.])
    np.testing.assert_array_equal(label_values([1., 2., 3., 4., 100.], thresholds),
                                  [0, 1, 1, 2, 2])
    assert fit_thresholds(train) == thresholds  # test values did not alter fit


@pytest.mark.parametrize("kind", ["duplicate", "unsorted", "null", "negative", "bad_range", "zero_volume"])
def test_bad_price_rows_fail_instead_of_compressing_horizon(kind):
    p = prices()
    if kind == "duplicate": p.index = pd.DatetimeIndex([p.index[0]] * len(p))
    if kind == "unsorted": p = p.iloc[::-1]
    if kind == "null": p.iloc[10, 3] = np.nan
    if kind == "negative": p.iloc[10, 4] = -1
    if kind == "bad_range": p.iloc[10, 1] = 0.01
    if kind == "zero_volume": p.iloc[10, 5] = 0
    with pytest.raises(ValueError): validate_prices(p)


def test_collapsed_training_thresholds_are_rejected():
    with pytest.raises(ValueError):
        fit_thresholds(pd.DataFrame({"future_vol": [0.1] * 20}))


def test_parser_uses_new_york_session_date_and_rejects_wrong_symbol():
    payload = {"chart": {"error": None, "result": [{
        "meta": {"symbol": "SPY", "exchangeTimezoneName": "America/New_York"},
        "timestamp": [1735779600],  # 2025-01-02 01:00 UTC = Jan 1 New York
        "indicators": {"quote": [{"open": [100.], "high": [102.],
            "low": [99.], "close": [101.], "volume": [1000]}],
            "adjclose": [{"adjclose": [100.]}]}}]}}
    p = parse_chart(payload)
    assert p.index[0] == pd.Timestamp("2025-01-01")
    bad = copy.deepcopy(payload)
    bad["chart"]["result"][0]["meta"]["symbol"] = "QQQ"
    with pytest.raises(ValueError): parse_chart(bad)


def test_parser_rejects_short_adjusted_close_array():
    payload = {"chart": {"result": [{"meta": {"symbol": "SPY"},
        "timestamp": [1735779600], "indicators": {"quote": [{
            "open": [100], "high": [101], "low": [99], "close": [100],
            "volume": [100]}], "adjclose": [{"adjclose": []}]}}]}}
    with pytest.raises(ValueError): parse_chart(payload)
