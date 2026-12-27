"""測試共用的假行情、假報價與假大盤狀態。"""

import numpy as np
import pandas as pd

from quant_trader.data.disposition import NOTHING
from quant_trader.data.quotes import COLUMNS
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
    names, rng = ["index_return", "quote", "after", "own", "lead"], np.random.default_rng(seed)
    out = pd.DataFrame(rng.normal(0, 0.1, (len(index), len(names))), index, names)
    out.iloc[:300, names.index("quote")] = np.nan
    following = index[1:].append(index[-1:] + pd.offsets.BDay())
    return out.assign(open=rng.normal(0, 0.1, len(index)), days_to_next=(following - index).days)


def sheet(**known):
    """報價表；沒給的欄位都是空的。"""
    return pd.DataFrame(known).reindex(columns=[*COLUMNS, "peer", "open"])


def quoted(raw, first=400):
    """實際開盤與假的報價：開盤前的貼近開盤、都是剛成交的，前一晚盤後的與其他股票推估的差得多一些；第 first 天起才有報價。"""
    gap, rng = np.log(raw.open / raw.close.shift()), np.random.default_rng(5)
    move, after = gap + rng.normal(0, 0.002, len(raw)), gap.shift(-1) + rng.normal(0, 0.004, len(raw))
    quotes = sheet(move=move, after=after, age=0.0, peer=gap + rng.normal(0, 0.004, len(raw)))
    return quotes.iloc[first:].reindex(raw.index).assign(open=gap)


def reported(*times, surprise=20.0):
    """假的財報紀錄：公布時間（UTC）與同樣的盈餘意外。"""
    return pd.DataFrame(dict(time=pd.to_datetime(list(times), utc=True), surprise=surprise))


def build(raw, quotes=None):
    """回傳清理後的行情、樣本位置、目標、到期日、波動與輸入表。"""
    frame = clean(raw)
    quotes = quoted(raw) if quotes is None else quotes
    x = features(frame, state(raw.index), "US", reported("2010-10-20T21:00:00Z", "2011-01-20T21:00:00Z"), quotes, NOTHING)
    rows, y, end, vol = panel.samples(frame, x)
    return frame, rows, y, end, vol, x.astype(np.float32).iloc[rows]
