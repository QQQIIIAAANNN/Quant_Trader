"""停損更新與出場判斷。"""

import pandas as pd

from quant_trader.models import ExitReason, Position, Regime


def initial_stop(entry_price: float, atr: float, params: dict) -> float:
    return entry_price - params["initial_stop_atr"] * atr


def update_stop(position: Position, bar: pd.Series, regime: Regime, params: dict) -> float:
    """依最高收盤與 ATR 計算移動停損；只上調不下調。"""
    raise NotImplementedError("T09")


def exit_reason(position: Position, recent: pd.DataFrame, params: dict) -> ExitReason | None:
    """recent：含指標欄位、截至今日的近期日 K。未觸發則回傳 None。"""
    raise NotImplementedError("T09")
