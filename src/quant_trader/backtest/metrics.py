"""績效指標。"""

import math

import pandas as pd

from quant_trader.models import Trade

TRADING_DAYS = 252


def summarize(equity: pd.Series, trades: list[Trade], exposure: pd.Series | None = None) -> dict[str, float]:
    """回傳 cagr, max_drawdown, sharpe, win_rate, profit_factor, avg_holding_days, trade_count, avg_exposure。"""
    pnls = [trade.pnl for trade in trades]
    gains = sum(p for p in pnls if p > 0)
    losses = -sum(p for p in pnls if p < 0)
    return {
        "cagr": cagr(equity),
        "max_drawdown": max_drawdown(equity),
        "sharpe": sharpe(equity),
        "win_rate": sum(p > 0 for p in pnls) / len(pnls) if pnls else math.nan,
        "profit_factor": gains / losses if losses > 0 else math.inf if gains > 0 else math.nan,
        "avg_holding_days": sum(t.holding_days for t in trades) / len(trades) if trades else math.nan,
        "trade_count": float(len(trades)),
        "avg_exposure": float(exposure.mean()) if exposure is not None else 1.0,
    }


def cagr(equity: pd.Series) -> float:
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    if years <= 0 or equity.iloc[0] <= 0:
        return math.nan
    return (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1


def max_drawdown(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1).min())


def sharpe(equity: pd.Series) -> float:
    """年化 Sharpe（無風險利率以 0 計）。"""
    returns = equity.pct_change().dropna()
    std = returns.std()
    return float(returns.mean() / std * math.sqrt(TRADING_DAYS)) if std > 0 else math.nan


def buy_and_hold(close: pd.Series, initial: float) -> pd.Series:
    close = close.dropna()
    return initial * close / close.iloc[0]
