"""總經資料：FRED 利率、VIX、USD/TWD。"""

from datetime import date

import pandas as pd


def fetch_fred(series_id: str, start: date, end: date) -> pd.Series:
    """從 FRED 公開 CSV 取得單一序列（免金鑰）。"""
    raise NotImplementedError("T03")


def fetch_macro_panel(universe: dict, start: date, end: date) -> pd.DataFrame:
    """合併成日頻表並向前填補。

    回傳欄位：us2y, fed_funds, vix, usdtwd。
    """
    raise NotImplementedError("T03")
