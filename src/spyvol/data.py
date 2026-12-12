"""Parse provider observations without silently deleting market sessions."""

import numpy as np
import pandas as pd

PRICE_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]


def parse_chart(payload):
    try:
        chart = payload["chart"]
        if chart.get("error"):
            raise ValueError(f"Provider error: {chart['error']}")
        result = chart["result"][0]
        if result["meta"]["symbol"] != "SPY":
            raise ValueError("Expected SPY observations")
        timestamps = result["timestamp"]
        quote = result["indicators"]["quote"][0]
        data = {k: quote[k] for k in ["open", "high", "low", "close", "volume"]}
        data["adj_close"] = result["indicators"]["adjclose"][0]["adjclose"]
        if not timestamps or any(len(v) != len(timestamps) for v in data.values()):
            raise ValueError("Empty or inconsistent provider arrays")
        dates = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(
            "America/New_York").normalize().tz_localize(None)
        frame = pd.DataFrame(data, index=dates)[PRICE_COLUMNS].astype(float)
        frame.index.name = "date"
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Missing/invalid chart response fields") from exc
    validate_prices(frame)
    return frame


def validate_prices(frame):
    if frame.empty or not set(PRICE_COLUMNS).issubset(frame.columns):
        raise ValueError("Empty prices or missing required columns")
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.hasnans:
        raise ValueError("Prices must have valid session dates")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Session dates must be unique and increasing")
    a = frame[PRICE_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError("Missing, non-finite or non-positive OHLCV observations")
    if ((frame["high"] < frame[["open", "close", "low"]].max(axis=1)) |
            (frame["low"] > frame[["open", "close", "high"]].min(axis=1))).any():
        raise ValueError("OHLC price ranges are inconsistent")
