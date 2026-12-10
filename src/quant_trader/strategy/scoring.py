"""綜合評分排序。"""

import pandas as pd


def rank_candidates(factors: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """factors：index 為 ticker，欄位為各因子（缺值視為 0）。

    回傳加上 score 欄並由高到低排序。
    """
    raise NotImplementedError("T07")
