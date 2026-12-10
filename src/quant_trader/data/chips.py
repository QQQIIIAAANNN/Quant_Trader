"""台股三大法人買賣超（FinMind）。"""

from datetime import date

import pandas as pd


def fetch_institutional_flows(ticker: str, start: date, end: date) -> pd.DataFrame:
    """回傳欄位：foreign_net, trust_net, dealer_net（單位：股）。"""
    raise NotImplementedError("T14")
