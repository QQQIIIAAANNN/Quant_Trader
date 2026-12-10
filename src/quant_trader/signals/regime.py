"""L1 總經環境。"""

import pandas as pd

from quant_trader.models import Regime


def regime_score(us_index: pd.Series, tw_index: pd.Series, macro: pd.DataFrame, params: dict) -> pd.Series:
    """五個條件各 -1/0/+1，加總為 -5～+5。輸入皆為收盤價或總經序列。"""
    raise NotImplementedError("T05")


def classify(score: pd.Series, params: dict) -> pd.Series:
    """分數 → Regime。"""
    raise NotImplementedError("T05")


def exposure_cap(regime: Regime, params: dict) -> float:
    return params["exposure_cap"][regime.value]
