"""總經資料：FRED 利率、VIX、USD/TWD。"""

from datetime import date
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

from quant_trader.data.market import fetch_many
from quant_trader.data.store import cached

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def fetch_fred(series_id: str, start: date, end: date) -> pd.Series:
    """從 FRED 公開 CSV 取得單一序列（免金鑰），缺值列會被移除。"""
    response = requests.get(
        FRED_CSV_URL, params={"id": series_id, "cosd": str(start), "coed": str(end)}, timeout=30
    )
    response.raise_for_status()
    return parse_fred_csv(response.text, series_id)


def parse_fred_csv(text: str, series_id: str) -> pd.Series:
    table = pd.read_csv(StringIO(text))
    dates = pd.DatetimeIndex(pd.to_datetime(table.iloc[:, 0]), name="date")
    values = pd.to_numeric(table[series_id], errors="coerce").to_numpy()
    return pd.Series(values, index=dates, name=series_id).dropna()


def fetch_macro(universe: dict, start: date, end: date, cache_dir: Path | None) -> dict[str, pd.Series]:
    """各序列保留原始日曆（不合併），由訊號層自行對齊。

    回傳鍵：us2y, fed_funds, vix, usdtwd。
    """
    macro = universe["macro"]
    quotes = fetch_many([macro["vix"], macro["usdtwd"]], start, end, cache_dir)
    series = {
        "vix": quotes[macro["vix"]]["close"],
        "usdtwd": quotes[macro["usdtwd"]]["close"],
    }
    for key, series_id in macro["fred"].items():
        frame = cached(
            f"fred_{series_id}_{start}_{end}",
            lambda sid=series_id: fetch_fred(sid, start, end).to_frame(),
            cache_dir,
        )
        series[key] = frame.iloc[:, 0]
    return series
