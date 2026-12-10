"""跨市場時間對齊：只使用決策當下已經收盤的資料。

台股 t 日 13:30 收盤時，最新可用的美股資料是 t-1 日（台灣時間 t 日清晨收盤）。
美股 t 日收盤時，台股 t 日早已收盤。
"""

import pandas as pd


def align_same_day(series: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """calendar 每一天取「當日（含）以前」最後一個值。"""
    return series.sort_index().reindex(calendar, method="ffill")


def align_next_day(series: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """原始日期 d 的值，從 calendar 中 d 之後的第一天才可用。"""
    shifted = series.sort_index()
    shifted.index = shifted.index + pd.Timedelta(days=1)
    return shifted.reindex(calendar, method="ffill")
