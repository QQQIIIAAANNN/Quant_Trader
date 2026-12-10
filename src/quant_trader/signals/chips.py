"""L4 籌碼分數（只用於台股）。"""

import pandas as pd


def chip_score(flows: pd.DataFrame, params: dict) -> pd.Series:
    """依 strategy.md L4 表格計分。"""
    raise NotImplementedError("T14")
