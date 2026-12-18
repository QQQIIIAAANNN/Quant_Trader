"""Score Kronos forecasts against realised 5-day returns and two simple baselines.

Usage:
    python research/kronos/evaluate.py <forecasts.parquet> [split-date]
"""
import sys

import numpy as np
import pandas as pd

from forecast import HORIZON, load_bars

SIGNALS = ["kronos", "mom20", "rev5"]


def with_outcomes(forecasts: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for symbol in forecasts["symbol"].unique():
        close = load_bars(symbol)["close"]
        frames.append(pd.DataFrame({
            "symbol": symbol,
            "date": close.index.values,
            "fwd": (close.shift(-HORIZON) / close - 1).values,
            "mom20": (close / close.shift(20) - 1).values,
            "rev5": (close.shift(5) / close - 1).values,
        }))
    return forecasts.merge(pd.concat(frames), on=["symbol", "date"]).dropna()


def spearman(a: pd.Series, b: pd.Series) -> float:
    return a.rank().corr(b.rank())


def score(df: pd.DataFrame, signal: str) -> dict:
    rank_ic = df.groupby("date").apply(lambda d: spearman(d[signal], d["fwd"]), include_groups=False)
    up = df[signal] > 0
    return {
        "signal": signal,
        "n": len(df),
        "ic": round(spearman(df[signal], df["fwd"]), 3),
        "rank_ic": round(rank_ic.mean(), 3),
        "hit": round((np.sign(df[signal]) == np.sign(df["fwd"])).mean(), 3),
        "fwd_if_up%": round(100 * df.loc[up, "fwd"].mean(), 2),
        "fwd_if_down%": round(100 * df.loc[~up, "fwd"].mean(), 2),
        "pct_up": round(up.mean(), 2),
    }


def main(path: str, split: str | None = None) -> None:
    df = with_outcomes(pd.read_parquet(path))
    df["market"] = np.where(df["symbol"].str.endswith(".TW"), "TW", "US")
    df["period"] = "all" if split is None else np.where(df["date"] < split, f"<{split}", f">={split}")
    rows = [{"market": m, "period": p, **score(part, s)}
            for (m, p), part in df.groupby(["market", "period"]) for s in SIGNALS]
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
