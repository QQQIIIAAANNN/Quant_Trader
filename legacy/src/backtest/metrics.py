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


def performance(curve, fills, initial, benchmark=None):
    """含首日成本。年換手率採雙邊金額之半除以平均淨值。"""
    equity = curve.equity
    start = pd.Series([initial], index=[equity.index[0] - pd.Timedelta(days=1)])
    path = pd.concat([start, equity])
    dd = max_drawdown(path)
    annual = cagr(path)
    yearly = equity.groupby(equity.index.year).last()
    yearly = yearly / yearly.shift(fill_value=initial) - 1
    wins = [f["pnl"] > 0 for f in fills if f["side"] == "SELL"]
    turnover = sum(f["price"] * f["shares"] for f in fills)

    def monthly(series):
        last = series.resample("ME").last()
        return last / last.shift(fill_value=initial) - 1

    return dict(
        cagr=annual,
        sharpe=sharpe(path),
        max_drawdown=dd,
        calmar=annual / -dd if dd else math.nan,
        avg_exposure=curve.exposure.mean(),
        turnover=turnover / (2 * equity.mean()) * 365.25 / (path.index[-1] - path.index[0]).days,
        trade_count=len(wins),
        win_rate=sum(wins) / len(wins) if wins else math.nan,
        monthly_win=(monthly(equity) > monthly(benchmark)).mean() if benchmark is not None else math.nan,
        worst_year=yearly.min(),
        yearly=yearly.to_dict(),
    )
