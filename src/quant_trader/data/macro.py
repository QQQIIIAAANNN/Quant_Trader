"""總經資料：VIX、USD/TWD。不使用聯準會利率。"""

from datetime import date
from pathlib import Path

import pandas as pd

from quant_trader.data.market import fetch_many


def fetch_macro(universe: dict, start: date, end: date, cache_dir: Path | None) -> dict[str, pd.Series]:
    """各序列保留原始日曆（不合併），由訊號層自行對齊。回傳鍵：vix, usdtwd。"""
    macro = universe["macro"]
    quotes = fetch_many([macro["vix"], macro["usdtwd"]], start, end, cache_dir)
    return {
        "vix": quotes[macro["vix"]]["close"],
        "usdtwd": quotes[macro["usdtwd"]]["close"],
    }
