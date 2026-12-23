"""L2 產業鏈強度。"""

import numpy as np
import pandas as pd


def leader_strength(close: pd.Series, params: dict) -> pd.Series:
    """站上 MA50 ±0.5、20 日報酬正負 ±0.5，範圍 -1～+1；資料不足的部分為 0。"""
    above_ma = np.sign(close - close.rolling(params["leader_ma"]).mean())
    momentum = np.sign(close.pct_change(params["leader_return_window"]))
    return (0.5 * above_ma.fillna(0) + 0.5 * momentum.fillna(0)).rename(close.name)


def chain_strength(leader_closes: dict[str, pd.Series], params: dict) -> pd.Series:
    """各龍頭強度的平均（龍頭的美股原始日曆）。"""
    strengths = [leader_strength(close, params) for close in leader_closes.values()]
    return pd.concat(strengths, axis=1).mean(axis=1)
