"""Score Kronos forecasts against realised 5-day returns and two simple baselines.

Usage:
    python research/kronos/evaluate.py <forecasts.parquet> [split-date]
"""
import sys

import numpy as np
import pandas as pd

from quant_trader.signals.technical import average_true_range

if __package__:
    from .forecast import HORIZON, load_bars
else:
    from forecast import HORIZON, load_bars

SIGNALS = ["kronos", "mom20", "rev5", "p_up", "median_ret", "q10", "q90"]


def with_outcomes(forecasts: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for symbol in forecasts["symbol"].unique():
        bars = load_bars(symbol)
        close = bars["close"]
        daily = close.pct_change()
        frames.append(pd.DataFrame({
            "symbol": symbol,
            "date": close.index.values,
            "fwd": (close.shift(-HORIZON) / close - 1).values,
            "realized": daily.pow(2).rolling(HORIZON).sum().shift(-HORIZON).pow(.5).values,
            "atr_pct": (average_true_range(bars, 14) / close).values,
            "hist20": (daily.rolling(20).std() * np.sqrt(HORIZON)).values,
            "mom20": (close / close.shift(20) - 1).values,
            "rev5": (close.shift(5) / close - 1).values,
        }))
    return forecasts.merge(pd.concat(frames), on=["symbol", "date"]).dropna()


def spearman(a: pd.Series, b: pd.Series) -> float:
    if a.nunique() < 2 or b.nunique() < 2:
        return np.nan
    return a.rank().corr(b.rank())


def score(df: pd.DataFrame, signal: str) -> dict:
    rank_ic = df.groupby("date").apply(lambda d: spearman(d[signal], d["fwd"]), include_groups=False)
    direction = df[signal] - (0.5 if signal == "p_up" else 0)
    up = direction > 0
    return {
        "signal": signal,
        "n": len(df),
        "ic": round(spearman(df[signal], df["fwd"]), 3),
        "rank_ic": round(rank_ic.mean(), 3), "rank_days": rank_ic.count(),
        "hit": round((np.sign(direction) == np.sign(df["fwd"])).mean(), 3),
        "fwd_if_up%": round(100 * df.loc[up, "fwd"].mean(), 2),
        "fwd_if_down%": round(100 * df.loc[direction < 0, "fwd"].mean(), 2),
        "pct_up": round(up.mean(), 2),
    }


def main(path: str, split: str | None = None) -> None:
    df = with_outcomes(pd.read_parquet(path).drop(columns="paths", errors="ignore"))
    if df.empty:
        raise ValueError("無配對結果")
    df["market"] = np.where(df["symbol"].str.endswith(".TW"), "TW", "US")
    df["period"] = "all" if split is None else np.where(df["date"] < split, f"<{split}", f">={split}")
    rows = [{"market": m, "period": p, **score(part, s)}
            for (m, p), part in df.groupby(["market", "period"]) for s in SIGNALS if s in df]
    print(pd.DataFrame(rows).to_string(index=False))
    if "pred_vol" in df:
        risk = []
        for (market, period), part in df.groupby(["market", "period"]):
            predictors = ["pred_vol", "atr_pct", "hist20"]
            by_symbol = pd.DataFrame([
                {s: spearman(group[s], group["realized"]) for s in predictors}
                for _, group in part.groupby("symbol")
            ])
            paired = by_symbol.dropna()
            risk.append({
                "market": market, "period": period, "n": len(part),
                **{s: spearman(part[s], part["realized"]) for s in predictors},
                **{f"within_{s}": paired[s].mean() for s in predictors},
                "symbols": len(paired),
                "beat_atr": int((paired.pred_vol > paired.atr_pct).sum()),
                "brier": ((part["p_up"] - (part["fwd"] > 0).astype(float)) ** 2).mean(),
                "coverage80": part["fwd"].between(part["q10"], part["q90"]).mean(),
            })
        print(pd.DataFrame(risk).round(4).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
