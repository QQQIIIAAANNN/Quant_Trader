"""台美股財報的公布時間與每股盈餘超出預估的幅度，取自 Yahoo 的財報日曆。"""

from datetime import date

import pandas as pd
import yfinance as yf
from yfinance.exceptions import YFRateLimitError

from quant_trader.data.store import _safe_name
from quant_trader.data.universe import CACHE, END

CALENDAR = "https://query1.finance.yahoo.com/v1/finance/visualization"
COLUMNS = dict(startdatetime="time", epssurprisepct="surprise")
PUBLISHED = "ERA"  # 其餘是排定的日期
PATIENCE = pd.Timedelta(days=3)  # 排定時間過後，來源可能隔幾天才補上結果；更久以前的是取消或漏記


def tidy(rows, now):
    """公布時間（UTC）與盈餘意外（%），由舊到新；排定的只留剛到期與之後的。"""
    table = rows.rename(columns=COLUMNS)
    table["time"] = pd.to_datetime(table.time, utc=True, format="ISO8601")
    table["surprise"] = table.surprise.astype(float)
    kept = (table.eventtype == PUBLISHED) | (table.time > now - PATIENCE)
    return table.loc[kept, list(COLUMNS.values())].sort_values("time", ignore_index=True)


def fetch_reports(symbol):
    """歷來的財報與下一次排定的時間；ETF 等沒有財報的代號回傳空表。"""
    body = dict(
        entityIdType="sp_earnings", query=dict(operator="eq", operands=["ticker", symbol]),
        includeFields=[*COLUMNS, "eventtype"], sortField="startdatetime", sortType="DESC", size=250, offset=0,
    )  # fmt: skip
    reply = yf.Ticker(symbol)._data.post(CALENDAR, params=dict(lang="en-US", region="US"), body=body)
    if reply.status_code == 401:  # 請求太密集時，yfinance 拿不到 Yahoo 的通行碼
        raise YFRateLimitError()
    reply.raise_for_status()
    table = reply.json()["finance"]["result"][0]["documents"][0]
    return tidy(pd.DataFrame(table["rows"], columns=[c["id"] for c in table["columns"]]), pd.Timestamp.now(tz="UTC"))


def path_of(symbol):
    return CACHE / "reports" / f"{_safe_name(symbol)}.parquet"


def reports_for(symbol):
    """只讀快取；沒有資料回傳空表。"""
    path = path_of(symbol)
    return pd.read_parquet(path) if path.exists() else pd.DataFrame(dict(time=pd.DatetimeIndex([], tz="UTC"), surprise=[]))


def update_reports(symbol):
    """行情快照終日之後還沒更新過才重抓。"""
    path = path_of(symbol)
    if path.exists() and date.fromtimestamp(path.stat().st_mtime) > END:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fetch_reports(symbol).to_parquet(path)
