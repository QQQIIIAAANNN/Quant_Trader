"""停損更新與出場判斷。皆以收盤價判斷，次一交易日開盤執行。"""

import pandas as pd

from quant_trader.models import ExitReason, Position, Regime


def initial_stop(entry_price: float, atr: float, params: dict) -> float:
    return entry_price - params["initial_stop_atr"] * atr


def update_stop(position: Position, atr: float, regime: Regime, params: dict) -> float:
    """最高收盤 − N×ATR（RISK_OFF 時收緊）；只上調不下調。"""
    multiple = params["trailing_stop_atr_risk_off"] if regime is Regime.RISK_OFF else params["trailing_stop_atr"]
    if pd.isna(atr):
        return position.stop_price
    return max(position.stop_price, position.highest_close - multiple * atr)


def exit_reason(position: Position, recent: pd.DataFrame, params: dict) -> ExitReason | None:
    """recent：截至今日的近期日 K（含 ma_short 與出場訊號欄）。依停損 → 訊號 → 趨勢破壞 → 時間停損判斷。"""
    today = recent.iloc[-1]
    if today["close"] <= position.stop_price:
        raised = position.stop_price > position.initial_stop
        return ExitReason.TRAILING_STOP if raised else ExitReason.INITIAL_STOP

    for name in params["exit_signals"]:
        if today[name]:
            return ExitReason(name.upper())

    days = params["trend_break_days"]  # None：停用
    tail = recent.tail(days or 0)
    if days and len(tail) == days and (tail["close"] < tail["ma_short"]).all():
        return ExitReason.TREND_BREAK

    max_days = params["max_holding_days"]  # None：停用
    if max_days and position.holding_days >= max_days:
        return ExitReason.TIME_STOP
    return None
