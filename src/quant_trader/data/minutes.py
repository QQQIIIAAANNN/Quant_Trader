"""一分鐘行情；Yahoo 只保留近期，更早的報價由這裡換算。都是 Hugging Face 上標示 MIT 的公開資料。

美股：2016 年起，含盤前盤後，涵蓋約九成的主要股票，https://huggingface.co/datasets/CryptoSpartan/stocks_bars_1m。
整份依代號排序，只下載需要的代號與欄位，全部主要股票約 2.4 GB。
台股：2019-01～2026-05 的日盤，https://huggingface.co/datasets/ediblepesto/stock_tw。
整份依日期排序，全部讀過一次，約 2.4 GB。
"""

import functools
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

FILE = "datasets/CryptoSpartan/stocks_bars_1m/stocks_bars_1m.parquet"
SAME_INDEX = {"SPY": "IVV"}  # 沒有收錄 SPY，改用同樣追蹤 S&P 500 的 IVV
TAIWAN_FILE = "datasets/ediblepesto/stock_tw/minute.parquet"
AUCTION = "13:25"  # 台股收盤集合競價從這時開始收單，13:30 成交
WORKERS = 6


@functools.cache
def layout():
    """檔案的中繼資料，與每個區塊第一個、最後一個代號。"""
    meta = pq.ParquetFile(HfFileSystem().open(FILE)).metadata
    column = meta.schema.names.index("ticker")
    stats = [meta.row_group(i).column(column).statistics for i in range(meta.num_row_groups)]
    return meta, np.array([s.min for s in stats]), np.array([s.max for s in stats])


def minute_bars(symbol):
    """每分鐘最後成交價，未還原分割與股利；沒有收錄的代號回傳空表。"""
    ticker = symbol.replace("-", ".")
    meta, first, last = layout()
    blocks = np.flatnonzero((first <= ticker) & (ticker <= last)).tolist()
    table = pq.ParquetFile(HfFileSystem().open(FILE), metadata=meta).read_row_groups(blocks, ["timestamp", "close", "ticker"])
    rows = table.filter(pc.equal(table["ticker"], ticker)).to_pandas()
    return pd.DataFrame(dict(Close=rows.close.to_numpy()), index=pd.DatetimeIndex(rows.timestamp))


def taiwan_before_close():
    """台股每天收盤集合競價以前的最後一筆，相對收盤價的對數漲跌：[交易日, 代號]。"""
    meta, key = pq.ParquetFile(HfFileSystem().open(TAIWAN_FILE)).metadata, ["date", "stock_id", "auction"]

    def last_prices(block):
        file = pq.ParquetFile(HfFileSystem().open(TAIWAN_FILE), metadata=meta)
        table = file.read_row_group(block, ["date", "minute", "stock_id", "close"])
        table = table.append_column("auction", pc.greater_equal(table["minute"], AUCTION)).filter(pc.greater(table["close"], 0))
        return table.drop_columns("minute").to_pandas(date_as_object=False).drop_duplicates(key, keep="last")

    with ThreadPoolExecutor(WORKERS) as pool:
        rows = pd.concat(pool.map(last_prices, range(meta.num_row_groups)))
    prices = rows.drop_duplicates(key, keep="last").pivot(index="date", columns=["auction", "stock_id"], values="close")
    return np.log(prices[False] / prices[True])
