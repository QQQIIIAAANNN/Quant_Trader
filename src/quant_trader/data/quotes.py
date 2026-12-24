"""開盤前最後的報價：相對前一日收盤的對數漲跌，索引是即將開盤的交易日。

台股：08:45 開盤的期貨。大盤用台指期；個股只採用成交活絡的個股期貨，冷門的第一筆成交常在現股開盤之後，等於偷看答案。
美股：美東 09:00 以前最後一筆盤前成交。Yahoo 只保留近兩三年，更新時併入先前存下的。
"""

import functools
from datetime import date

import numpy as np
import pandas as pd
import yfinance as yf

from quant_trader.data.store import _safe_name
from quant_trader.data.universe import CACHE, END, START, finmind

INDEX = "^TWII"
NOTHING = pd.Series(index=pd.DatetimeIndex([]), dtype=float)
MIN_CONTRACTS = 1000  # 個股期貨近 20 日成交量中位數的下限（口）
SPANS = ["730d", "2y"]  # 前者是交易日，將近三年；上市兩到三年的股票會被拒絕，改抓後者
PREMARKET, CUTOFF, OPEN, CLOSE = (pd.Timedelta(hours=h) for h in (4, 9, 9.5, 16))  # 美東時間


@functools.cache
def futures_codes():
    """台股代號對應的期貨代碼；個股期貨的名稱是股票簡稱加上「期貨」。"""
    contracts, stocks = finmind("TaiwanFutOptDailyInfo"), finmind("TaiwanStockInfo")
    contracts = contracts[(contracts.type == "TaiwanFuturesDaily") & contracts.code.str.fullmatch("[A-Z]{2}F")]
    code = dict(zip(contracts.name, contracts.code))
    pairs = {s.stock_id: code.get(f"{s.stock_name}期貨") for s in stocks.itertuples()}
    return {stock: c for stock, c in pairs.items() if c}


def futures_code(symbol):
    return "TX" if symbol == INDEX else futures_codes().get(symbol.split(".")[0])


def is_taiwan(symbol):
    return symbol == INDEX or symbol.endswith((".TW", ".TWO"))


def futures_moves(rows):
    """日盤開盤價相對前一日結算價，取當天成交量最大的合約。"""
    single = ~rows.contract_date.str.contains("/")  # 斜線是跨月價差單
    rows = rows[single & (rows.trading_session == "position") & (rows.volume > 0) & (rows.open > 0)]
    rows = rows.assign(date=pd.to_datetime(rows.date)).sort_values(["date", "volume"])
    usual = rows.groupby("date").volume.sum().rolling(20, min_periods=10).median().shift()
    main = rows.drop_duplicates("date", keep="last").set_index("date")
    return np.log(main.open / (main.close - main.spread))[usual >= MIN_CONTRACTS]


def premarket_moves(hours):
    """盤前最後一筆成交相對前一日收盤；除息日的前收先扣掉股利。hours：含盤前的小時線。"""
    local = hours.index.tz_localize(None)
    day, time = local.normalize(), local - local.normalize()

    def last(begin, end):
        inside = (time >= begin) & (time < end)
        return hours.Close[inside].groupby(day[inside]).last()

    quote, close = last(PREMARKET, CUTOFF), last(OPEN, CLOSE)
    before = close.reindex(close.index.union(quote.index)).ffill().shift()
    return np.log(quote / (before - hours.Dividends.groupby(day).sum())).dropna()


def fetch_quotes(symbol):
    """股票或大盤歷來的開盤前報價；台股只有設有期貨的才有來源。"""
    if is_taiwan(symbol):
        rows = finmind("TaiwanFuturesDaily", data_id=futures_code(symbol), start_date=str(START), end_date=str(date.today()))
        return futures_moves(rows)
    for span in SPANS:
        hours = yf.Ticker(symbol).history(interval="1h", prepost=True, auto_adjust=False, period=span)
        if len(hours):
            return premarket_moves(hours)
    return NOTHING


def path_of(symbol):
    return CACHE / "quotes" / f"{_safe_name(symbol)}.parquet"


def quotes_for(symbol):
    """只讀快取；沒有資料回傳空序列。"""
    path = path_of(symbol)
    return pd.read_parquet(path).move if path.exists() else NOTHING


def update_quotes(symbol):
    """行情快照終日之後還沒更新過才重抓，並保留來源已經刪除的舊報價。"""
    path = path_of(symbol)
    if path.exists() and date.fromtimestamp(path.stat().st_mtime) > END:
        return
    moves = fetch_quotes(symbol).combine_first(quotes_for(symbol))
    path.parent.mkdir(parents=True, exist_ok=True)
    moves.rename_axis("date").to_frame("move").to_parquet(path)
