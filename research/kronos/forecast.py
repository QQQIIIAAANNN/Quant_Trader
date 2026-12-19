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
SYMBOLS = ["0050.TW", "2317.TW", "2330.TW", "2344.TW", "2345.TW", "2382.TW", "2408.TW",
           "2474.TW", "3008.TW", "3017.TW", "3231.TW", "6669.TW",
           "AAPL", "AMD", "ANET", "AVGO", "CSCO", "MU", "NVDA", "QQQ", "SPY"]
HORIZON = 5
BATCH = 32
COLUMNS = ["open", "high", "low", "close", "volume"]


def load_bars(symbol: str) -> pd.DataFrame:
    from quant_trader.data.market import clean_ohlcv

    df = clean_ohlcv(pd.read_parquet(CACHE / f"ohlcv_{symbol}_{SNAPSHOT}.parquet")).dropna()
    return df[df["volume"] > 0]


def load_predictor(model_name: str):
    import torch

    sys.path.append(os.environ["KRONOS_DIR"])
    from model import Kronos, KronosPredictor, KronosTokenizer

    torch.manual_seed(42)
    weights = Path(os.environ["KRONOS_WEIGHTS"])
    tokenizer = KronosTokenizer.from_pretrained(weights / "Kronos-Tokenizer-base")
    model = Kronos.from_pretrained(weights / model_name)
    return KronosPredictor(model, tokenizer, device="cpu", max_context=512)


def forecast_dates(bars: pd.DataFrame, lookback: int, start: str, end: str) -> list[int]:
    """Every HORIZON-th bar in [start, end], so forecast windows do not overlap."""
    if lookback <= 0:
        raise ValueError("視窗必須為正")
    # 用同一市場的共同起點，避免上市日不同造成每日橫斷面只剩單一股票。
    first = max(lookback - 1, bars.index.searchsorted(pd.Timestamp(start)))
    stop = bars.index.searchsorted(pd.Timestamp(end), side="right")
    return list(range(first, stop - HORIZON, HORIZON))


def forecast_symbol(predictor, bars, lookback, samples, start, end) -> list[dict]:
    if samples < 1:
        raise ValueError("至少取樣一次")
    rows = []
    for i in forecast_dates(bars, lookback, start, end):
        window = bars.iloc[i - lookback + 1:i + 1][COLUMNS]
        stamps = pd.Series(window.index)
        future = pd.Series(pd.bdate_range(window.index[-1], periods=HORIZON + 1)[1:])
        paths = []
        # predict_batch 會平均同一輸入的取樣，每列只取一次即可保留所有路徑。
        for offset in range(0, samples, BATCH):
            n = min(BATCH, samples - offset)
            predictions = predictor.predict_batch(
                [window] * n, [stamps] * n, [future] * n, pred_len=HORIZON,
                T=1.0, top_p=0.9, sample_count=1, verbose=False,
            )
            paths.extend(p["close"].to_numpy() for p in predictions)
        returns = np.asarray(paths, dtype=float) / window["close"].iloc[-1] - 1
        if returns.shape != (samples, HORIZON) or not np.isfinite(returns).all():
            raise ValueError("預測路徑缺漏或無效")
        terminal = returns[:, -1]
        low, median, high = np.quantile(terminal, [.1, .5, .9])
        rows.append({
            "date": window.index[-1], "kronos": terminal.mean(), "paths": returns.tolist(),
            "p_up": (terminal > 0).mean(), "median_ret": median,
            "q10": low, "q90": high, "pred_vol": terminal.std(),
        })
    return rows


def main(model_name, lookback, samples, start, end, out):
    predictor = load_predictor(model_name)
    frames = []
    for symbol in SYMBOLS:
        rows = forecast_symbol(predictor, load_bars(symbol), int(lookback), int(samples), start, end)
        if not rows:
            raise ValueError(f"{symbol} 缺少完整預測視窗")
        frames.append(pd.DataFrame(rows).assign(symbol=symbol))
        print(symbol, len(rows), flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:7])
