"""L4 籌碼分數（只用於台股）。"""

import pandas as pd


def chip_score(flows: pd.DataFrame, params: dict) -> pd.Series:
    """依 strategy.md L4 表格計分，範圍 -0.5～+1。

    法人資料於收盤後才公布，回傳值已延後一個交易日（t 日的分數只用到 t-1 日以前的資料）。
    """
    window, streak = params["net_window"], params["trust_streak"]
    foreign_sum = flows["foreign_net"].rolling(window).sum()
    trust_sum = flows["trust_net"].rolling(window).sum()
    trust_streak = (flows["trust_net"] > 0).astype(float).rolling(streak).min() == 1

    score = (
        0.5 * (foreign_sum + trust_sum > 0)
        + 0.5 * trust_streak
        - 0.5 * ((foreign_sum < 0) & (trust_sum <= 0))
    )
    return score.where(foreign_sum.notna() & trust_sum.notna()).shift(1)
