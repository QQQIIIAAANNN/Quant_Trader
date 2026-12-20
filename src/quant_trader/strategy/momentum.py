"""只做多的月調倉候選。訊號可在收盤後計算，持倉與現金由執行端管理。"""
import pandas as pd

from quant_trader.models import Market
from quant_trader.signals.prices import above


def signals(frame, market):
    close = frame["close"]
    six, year = close.shift(120), close.shift(240)
    amount = frame["amount"].rolling(20).median()
    liquid = amount >= (100_000_000 if market == Market.TW else 20_000_000)
    eligible = above(close, six) & above(close, year) & liquid & (frame["segment"] == frame["segment"].shift(240))
    score = ((close / six + close / year) / 2 - 1).where(eligible)
    return score, {"momentum": (eligible, eligible)}


def targets(score, entry, keep, held, slots):
    allowed = entry.where(~entry.index.isin(held), keep)
    ranks = score.where(allowed).dropna().sort_values(ascending=False, kind="stable")
    return list(ranks.index[:slots])
