"""只做多的月調倉候選。訊號可在收盤後計算，持倉與現金由執行端管理。"""

import pandas as pd

from quant_trader.models import Market
from quant_trader.signals.prices import above


def signals(frame, market):
    close = frame["close"]
    six, year = close.shift(120), close.shift(240)
    amount = frame["amount"].rolling(20).median()
    liquid = amount >= (100_000_000 if market == Market.TW else 20_000_000)
    eligible = (
        above(close, six) & above(close, year) & liquid & (frame["segment"] == frame["segment"].shift(240))
    )
    score = ((close / six + close / year) / 2 - 1).where(eligible)
    return score, {"momentum": (eligible, eligible)}


def targets(score, entry, keep, held, slots):
    allowed = entry.where(~entry.index.isin(held), keep)
    ranks = score.where(allowed).dropna().sort_values(ascending=False, kind="stable")
    return list(ranks.index[:slots])


def candidates(settings, method, next_day=None):
    """月末只用日曆判定換股，空清單也必須出清原持股。"""
    from quant_trader.backtest.sleeve import COLUMNS, close_time

    market = Market(settings["market"])
    bars = settings["bars"]

    def panel(name):
        return pd.DataFrame({s: b[name] for s, b in bars.items()})

    close = panel("close")
    dates = close.index
    if method == "monthly":
        score, _ = signals(dict(close=close, amount=close * panel("volume"), segment=close * 0), market)
        following = dates.to_series().shift(-1)
        if next_day is not None:
            following.iloc[-1] = pd.Timestamp(next_day)
        dates = dates[(dates.month != following.dt.month) & following.notna()]
        thesis, reason, horizon = "monthly_momentum", "rotation", 21
    elif method == "macd":
        valid = panel("macd_ok") & (panel("pullback") | panel("breakout"))
        score = panel("rs_return").rank(axis=1, pct=True).where(valid & panel("atr").gt(0))
        dates = dates[score.notna().any(axis=1)]
        thesis, reason, horizon = "macd_trend", "atr_stop", 126
    else:
        raise ValueError(method)
    rows = []
    previous = set()
    for day in dates:
        values = score.loc[day].dropna().sort_values(ascending=False, kind="stable")
        if method == "monthly":
            values = values.head(8).rank(pct=True)
        stamp = close_time(day, market)
        for name, val in values.items():
            rows.append((day, market.value, name, "M", "enter", val, horizon, thesis, reason, [], stamp))
        if method == "monthly":
            for name in sorted(previous - set(values.index)):
                rows.append((day, market.value, name, "M", "exit", 0.0, horizon, thesis, reason, [], stamp))
            previous = set(values.index)
    return pd.DataFrame(rows, columns=COLUMNS)
