"""美股 2016 年起的一分鐘行情，含盤前盤後；Yahoo 只保留近期，更早的報價由這裡換算。

來源：https://huggingface.co/datasets/CryptoSpartan/stocks_bars_1m（標示 MIT，涵蓋約九成的主要股票）。
整份是一個依代號排序的檔案，只下載需要的代號與欄位，全部主要股票約 2.4 GB。
"""

import functools

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

FILE = "datasets/CryptoSpartan/stocks_bars_1m/stocks_bars_1m.parquet"
SAME_INDEX = {"SPY": "IVV"}  # 沒有收錄 SPY，改用同樣追蹤 S&P 500 的 IVV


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
