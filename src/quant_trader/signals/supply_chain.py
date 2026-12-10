"""L2 產業鏈強度與美股 → 台股時間對齊。"""

import pandas as pd


def chain_strength(leader_closes: dict[str, pd.Series], params: dict) -> pd.Series:
    """各龍頭（站上 MA50 ±0.5、20 日報酬正負 ±0.5）的平均，範圍 -1～+1。"""
    raise NotImplementedError("T06")


def align_us_to_tw(us_series: pd.Series, tw_calendar: pd.DatetimeIndex) -> pd.Series:
    """美股 t 日的值，放到台股 t 日之後的第一個交易日。"""
    raise NotImplementedError("T06")
