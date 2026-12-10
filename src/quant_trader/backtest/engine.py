"""逐日回測：t 日收盤算訊號，t+1 日開盤成交。"""

from dataclasses import dataclass
from datetime import date

import pandas as pd

from quant_trader.models import Market, Trade


@dataclass
class BacktestResult:
    equity: dict[Market, pd.Series]
    trades: list[Trade]
    metrics: dict[Market, dict[str, float]]


def run_backtest(settings: dict, universe: dict, start: date, end: date) -> BacktestResult:
    """每日流程：更新持倉與停損 → 出場 → 選股評分 → 次日開盤進場。

    台股、美股帳戶分開計算資金與績效。
    """
    raise NotImplementedError("T12")
