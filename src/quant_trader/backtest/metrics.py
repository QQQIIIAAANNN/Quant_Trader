"""績效指標。"""

import pandas as pd

from quant_trader.models import Trade


def summarize(equity_curve: pd.Series, trades: list[Trade]) -> dict[str, float]:
    """回傳 cagr, max_drawdown, sharpe, win_rate, profit_factor, avg_holding_days, trade_count。"""
    raise NotImplementedError("T11")
