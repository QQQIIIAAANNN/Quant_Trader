"""價格比較。

Yahoo 還原價每次下載約有 1e-6 的相對誤差，台股又以檔位跳動、平盤（兩價相等）很常見。
跨日比較價格時，差距小於 PRICE_TOLERANCE 視為相等，避免平盤被下載誤差隨機判成漲跌。
"""

import pandas as pd

PRICE_TOLERANCE = 1e-5


def above(a: pd.Series, b: pd.Series) -> pd.Series:
    """a 明確高於 b（超過容許誤差）。"""
    return a > b * (1 + PRICE_TOLERANCE)
