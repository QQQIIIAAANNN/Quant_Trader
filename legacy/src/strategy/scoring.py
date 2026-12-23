"""綜合評分排序。"""

import pandas as pd


def rank_candidates(factors: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """factors：index 為 ticker，欄位為各因子（缺欄或缺值視為 0）。

    回傳加上 score 欄並由高到低排序。
    """
    table = factors.reindex(columns=list(weights)).fillna(0.0).astype(float)
    score = (table * pd.Series(weights)).sum(axis=1)
    return factors.assign(score=score).sort_values("score", ascending=False, kind="stable")
