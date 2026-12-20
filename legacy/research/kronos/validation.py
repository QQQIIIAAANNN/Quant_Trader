"""只在 Kronos-base 公開後，按市場預定交易日逐期重建預測。"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from quant_trader.config import market_of, resolve_path
from quant_trader.signals.prices import above
from research.kronos.chart import PERIODS, SAMPLES, calendar, paths, validate
from research.kronos.forecast import SYMBOLS, load_bars
from research.trend.fundamentals import END, PARAMS

FIRST = PARAMS["validation_start"]
OUT = resolve_path("reports/validation")


def windows(days):
    """每 20 日取樣一次，60 日僅取不重疊的起點。"""
    for i in range(0, len(days), 20):
        horizons = [n for n in PERIODS if i % n == 0 and i + n < len(days)]
        if horizons:
            yield days[i], days[i + 1:i + 1 + max(horizons)], horizons


def reconstruct(symbol):
    market = market_of(symbol)
    frame = load_bars(symbol)
    days = calendar(market).sessions_in_range(FIRST, END)
    rows = []
    for day, dates, horizons in windows(days):
        if day not in frame.index:
            raise ValueError(f"{symbol} 缺少預測日起點 {day.date()}")
        history = frame.loc[:day]
        last = float(history.close.iloc[-1])
        vol = np.log(history.close.tail(21)).diff().std()
        generated = paths(symbol, history, dates, audit=True)
        for n in horizons:
            target = dates[n-1]
            if target not in frame.index:
                raise ValueError(f"{symbol} 缺少到期行情 {target.date()}")
            prefix = generated[:, :n]
            try:
                validate(prefix, n)
            except ValueError:
                print("失效", symbol, day.date(), n, "最小值", prefix.min(), flush=True)
                rows.append(dict(symbol=symbol, market=market.value, as_of=day, target=target,
                                 horizon=n, samples=SAMPLES, valid=False))
                continue
            terminal = generated[:, n-1, 3]
            low, mid, high = np.quantile(terminal, [.1, .5, .9])
            rows.append(dict(symbol=symbol, market=market.value, as_of=day, target=target, horizon=n,
                             valid=True, samples=SAMPLES, last=last, median=mid, p10=low, p90=high,
                             up=int(above(terminal, last).sum()), sigma=vol * np.sqrt(n),
                             actual=frame.at[target, "close"]))
        print(symbol, day.date(), horizons, flush=True)
    return pd.DataFrame(rows)


def backfill(workers):
    if workers == 1:
        tables = list(map(reconstruct, SYMBOLS))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tables = list(pool.map(reconstruct, SYMBOLS))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(OUT / "history.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    backfill(parser.parse_args().workers)
