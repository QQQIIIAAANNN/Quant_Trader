"""只做多的月調倉候選。訊號可在收盤後計算，持倉與現金由執行端管理。"""
import pandas as pd

from quant_trader.models import Market
from quant_trader.signals.prices import above
from quant_trader.signals.technical import relative_strength_index

METHODS = ("momentum", "breakout", "ma", "rsi")


def signals(frame, market):
    """單一價格基準內計算，輸入為交易日 × 股票的寬表。"""
    close = frame["close"]
    high = frame["high"].shift().rolling(55).max()
    low = frame["low"].shift().rolling(20).min()
    volume = frame["volume"]
    breakout = above(close, high) & (volume >= volume.shift().rolling(20).mean() * 1.5)
    trend = above(close.rolling(20).mean(), close.rolling(60).mean())
    rsi = relative_strength_index(close, 14)
    for t in frame["segment"].columns[frame["segment"].max() > 0]:
        rsi[t] = close[t].groupby(frame["segment"][t]).transform(lambda s: relative_strength_index(s, 14))
    rebound = (rsi.shift() <= 30) & (rsi > 30)
    weak = (rsi.shift() >= 70) & (rsi < 70)

    def recent(flag):
        return flag.rolling(20).max().eq(1)

    six, year = close.shift(120), close.shift(240)
    amount = frame["amount"].rolling(20).median()
    liquid = amount >= (100_000_000 if market == Market.TW else 20_000_000)
    eligible = above(close, six) & above(close, year) & liquid & (frame["segment"] == frame["segment"].shift(240))
    score = ((close / six + close / year) / 2 - 1).where(eligible)
    return score, {
        "momentum": (eligible, eligible),
        "breakout": (recent(breakout) & ~above(low, close), ~above(low, close)),
        "ma": (recent(trend & ~trend.shift(fill_value=False)) & trend, trend),
        "rsi": (recent(rebound) & (rsi > 30) & ~recent(weak), ~recent(weak) & (rsi > 30)),
    }


def targets(score, entry, keep, held, slots):
    allowed = entry.where(~entry.index.isin(held), keep)
    ranks = score.where(allowed).dropna().sort_values(ascending=False, kind="stable")
    return list(ranks.index[:slots])
