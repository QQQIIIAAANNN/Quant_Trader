"""台股三大法人買賣超（FinMind，2012-05 起）：收盤後公布，隔天開盤前可用。"""

import pandas as pd

from quant_trader.data.store import _safe_name
from quant_trader.data.universe import CACHE, finmind

DATASET = "TaiwanStockInstitutionalInvestorsBuySell"
FIRST = pd.Timestamp("2012-05-02")
GROUPS = dict(foreign=["Foreign_Investor"], trust=["Investment_Trust"], dealer=["Dealer", "Dealer_self", "Dealer_Hedging"])
EMPTY = pd.DataFrame(columns=list(GROUPS), index=pd.DatetimeIndex([], name="date"), dtype=float)


def fetch_flows(symbol, start, end):
    """每日買超股數，賣超為負。"""
    raw = finmind(DATASET, data_id=symbol.split(".")[0], start_date=f"{start:%Y-%m-%d}", end_date=f"{end:%Y-%m-%d}")
    if raw.empty:
        return EMPTY
    raw["net"] = raw.buy.astype(float) - raw.sell.astype(float)
    table = raw.pivot_table(index="date", columns="name", values="net", aggfunc="sum")
    table.index = pd.DatetimeIndex(table.index, name="date")
    return pd.DataFrame({k: table.reindex(columns=names).sum(axis=1) for k, names in GROUPS.items()})


def path_of(symbol):
    return CACHE / f"flows_{_safe_name(symbol)}.parquet"


def flows_for(symbol):
    """只讀快取；沒有資料回傳空表。"""
    path = path_of(symbol)
    return pd.read_parquet(path) if path.exists() else EMPTY


def update_flows(symbol, until):
    """接續已存的資料，補到 until。"""
    saved = flows_for(symbol)
    start = saved.index[-1] + pd.Timedelta(days=1) if len(saved) else FIRST
    if start <= until:
        pd.concat([saved, fetch_flows(symbol, start, until)]).to_parquet(path_of(symbol))
