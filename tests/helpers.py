"""測試共用的假行情、假報價與假大盤狀態。"""

import numpy as np
import pandas as pd

from quant_trader.forecast import panel
from quant_trader.forecast.features import clean, features

N = 600


def bars(seed=0, n=N):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    open_ = close * np.exp(rng.normal(0, 0.005, n))
    index = pd.bdate_range("2010-01-01", periods=n, name="date")
    high, low = np.maximum(open_, close) * 1.01, np.minimum(open_, close) * 0.99
    return pd.DataFrame(dict(open=open_, high=high, low=low, close=close, volume=rng.uniform(1e5, 1e6, n)), index=index)


def state(index, seed=9):
    """假的大盤狀態，欄位與 market_state 相同；大盤報價從第 300 天開始才有。"""
    names = ["index_return", "quote", "after", "own", "lead"]
    out = pd.DataFrame(np.random.default_rng(seed).normal(0, 0.1, (len(index), len(names))), index, names)
    out.iloc[:300, names.index("quote")] = np.nan
    following = index[1:].append(index[-1:] + pd.offsets.BDay())
    return out.assign(days_to_next=(following - index).days)


def quoted(raw, first=400):
    """假的報價：開盤前的貼近實際開盤、都是剛成交的，前一晚盤後的與其他股票推估的差得多一些；從第 first 天開始才有。"""
    gap, rng = np.log(raw.open / raw.close.shift()), np.random.default_rng(5)
    move, after = gap + rng.normal(0, 0.002, len(raw)), gap.shift(-1) + rng.normal(0, 0.004, len(raw))
    return pd.DataFrame(dict(move=move, after=after, age=0.0, peer=gap + rng.normal(0, 0.004, len(raw)))).iloc[first:]


def build(raw, quotes=None):
    """回傳清理後的行情、樣本位置、目標、到期日、波動與輸入表。"""
    frame = clean(raw)
    quotes = quoted(raw) if quotes is None else quotes
    x = features(frame, state(raw.index), "US", ["2010-10-20T21:00:00Z", "2011-01-20T21:00:00Z"], quotes)
    rows, y, end, vol = panel.samples(frame, x)
    return frame, rows, y, end, vol, x.astype(np.float32).iloc[rows]
