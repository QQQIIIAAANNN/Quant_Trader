"""測試共用的假行情與假大盤狀態。"""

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
    """假的大盤狀態，欄位與 market_state 相同。"""
    names = ["days_to_next", "index_return", "own", "lead"]
    return pd.DataFrame(np.random.default_rng(seed).normal(0, 1, (len(index), len(names))), index, names)


def build(raw):
    """回傳清理後的行情、樣本位置、目標、到期日、波動與輸入表。"""
    frame = clean(raw)
    x = features(frame, state(raw.index), "US", ["2010-10-20T21:00:00Z", "2011-01-20T21:00:00Z"])
    rows, y, end, vol = panel.samples(frame, x)
    return frame, rows, y, end, vol, x.astype(np.float32).iloc[rows]
