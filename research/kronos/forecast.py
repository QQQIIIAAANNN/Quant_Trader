"""Kronos zero-shot forecasts of the 5-day return, from cached daily bars.

Needs the Kronos source and weights (see docs/backtest_kronos.md):
    KRONOS_DIR      clone of github.com/shiyu-coder/Kronos
    KRONOS_WEIGHTS  folder with Kronos-Tokenizer-base and Kronos-small

Usage:
    python research/kronos/forecast.py <model> <lookback> <samples> <start> <end> <out.parquet>
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache"
SNAPSHOT = "2003-01-01_2026-11-30"
KRONOS_DIR = Path(os.environ["KRONOS_DIR"])
WEIGHTS = Path(os.environ["KRONOS_WEIGHTS"])
sys.path.append(str(KRONOS_DIR))
from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402

SYMBOLS = ["0050.TW", "2317.TW", "2330.TW", "2344.TW", "2345.TW", "2382.TW", "2408.TW",
           "2474.TW", "3008.TW", "3017.TW", "3231.TW", "6669.TW",
           "AAPL", "AMD", "ANET", "AVGO", "CSCO", "MU", "NVDA", "QQQ", "SPY"]
HORIZON = 5
BATCH = 32
COLUMNS = ["open", "high", "low", "close", "volume"]


def load_bars(symbol: str) -> pd.DataFrame:
    df = pd.read_parquet(CACHE / f"ohlcv_{symbol}_{SNAPSHOT}.parquet").dropna()
    return df[df["volume"] > 0]


def load_predictor(model_name: str) -> KronosPredictor:
    tokenizer = KronosTokenizer.from_pretrained(WEIGHTS / "Kronos-Tokenizer-base")
    model = Kronos.from_pretrained(WEIGHTS / model_name)
    return KronosPredictor(model, tokenizer, device="cpu", max_context=512)


def forecast_dates(bars: pd.DataFrame, lookback: int, start: str, end: str) -> list[int]:
    """Every HORIZON-th bar in [start, end], so forecast windows do not overlap."""
    return [i for i in range(lookback, len(bars) - 1, HORIZON)
            if pd.Timestamp(start) <= bars.index[i] <= pd.Timestamp(end)]


def forecast_symbol(predictor, bars, lookback, samples, start, end) -> list[tuple]:
    positions = forecast_dates(bars, lookback, start, end)
    rows = []
    for chunk in np.array_split(positions, max(1, -(-len(positions) // BATCH))):
        windows = [bars.iloc[i - lookback + 1:i + 1] for i in chunk]
        future = [pd.Series(pd.bdate_range(w.index[-1], periods=HORIZON + 1)[1:]) for w in windows]
        preds = predictor.predict_batch([w[COLUMNS] for w in windows], [pd.Series(w.index) for w in windows],
                                        future, pred_len=HORIZON, T=1.0, top_p=0.9,
                                        sample_count=samples, verbose=False)
        for w, p in zip(windows, preds):
            rows.append((w.index[-1], p["close"].iloc[-1] / w["close"].iloc[-1] - 1))
    return rows


def main(model_name, lookback, samples, start, end, out):
    predictor = load_predictor(model_name)
    frames = []
    for symbol in SYMBOLS:
        rows = forecast_symbol(predictor, load_bars(symbol), int(lookback), int(samples), start, end)
        frames.append(pd.DataFrame(rows, columns=["date", "kronos"]).assign(symbol=symbol))
        print(symbol, len(rows), flush=True)
    pd.concat(frames).to_parquet(out)


if __name__ == "__main__":
    main(*sys.argv[1:7])
