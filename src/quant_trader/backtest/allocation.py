"""純多頭 ETF／現金基準與主動帳戶的逐日比較。"""

import math

import numpy as np
import pandas as pd

from quant_trader.backtest.costs import trade_cost
from quant_trader.backtest.engine import simulate
from quant_trader.backtest.metrics import cagr, max_drawdown, sharpe
from quant_trader.models import Market, MarketData, Side


def passive_curve(bars: pd.DataFrame, market: Market, capital: float, weight: float, costs: dict) -> pd.Series:
    """首日收盤起算，下一交易日開盤建倉，之後每年首個開盤再平衡。"""
    if not 0 <= weight <= 1 or capital <= 0 or len(bars) < 2:
        raise ValueError("需正本金、0～1 權重及至少兩個交易日")
    prices = bars[["open", "close"]].copy()
    if not np.isfinite(prices.close).all() or (prices.close <= 0).any():
        raise ValueError("基準行情有缺漏或價格無效")
    if "volume" in bars:
        prices["open"] = prices.open.where(bars.volume > 0)
    cash, shares = capital, 0
    values = [capital]
    last_year = None
    for day, price, close in prices.iloc[1:].itertuples(name=None):
        if day.year != last_year and 0 < price < math.inf:
            last_year = day.year
            units = math.floor((cash + shares * price) * weight / price) - shares
            side = Side.BUY if units > 0 else Side.SELL
            fee = trade_cost(market, side, price, abs(units), costs, is_etf=True)
            while units > 0 and price * units + fee > cash:
                units -= 1
                fee = trade_cost(market, side, price, units, costs, is_etf=True)
            if units and cash >= price * units + fee:
                cash -= price * units + fee
                shares += units
        values.append(cash + shares * close)
    return pd.Series(values, index=bars.index, dtype=float)


def period_stats(equity: pd.Series, benchmark: pd.Series, freq: str) -> dict:
    """首尾期間均納入，以期末淨值對上期期末（首期對本金）計算。"""
    def returns(curve):
        ends = curve.groupby(curve.index.to_period(freq)).last()
        return ends / ends.shift(fill_value=curve.iloc[0]) - 1

    r, ref = returns(equity), returns(benchmark)
    down = ref < 0
    return {
        "periods": len(r),
        "positive": (r > 0).mean(),
        "beat": (r > ref).mean(),
        "down_periods": int(down.sum()),
        "beat_down": (r[down] > ref[down]).mean(),
    }


def compare(data: MarketData, benchmark: pd.DataFrame, settings: dict, start, end):
    market = data.market
    key = market.value.lower()
    initial = settings["capital"][key]["initial"]
    first = benchmark["close"].first_valid_index()
    if first is None:
        raise ValueError("找不到基準 ETF")
    if 100 not in settings["research"]["etf_weights_pct"]:
        raise ValueError("ETF 比較需包含 100% 基準")
    missing = [symbol for symbol, bars in data.bars.items() if bars["close"].dropna().empty]
    if missing:
        raise ValueError(f"主動策略缺少行情：{missing}")
    active = simulate(data, settings, max(pd.Timestamp(start), first), pd.Timestamp(end), initial)
    prices = benchmark.reindex(active.equity.index)
    curves = {
        f"etf_{pct}": passive_curve(prices, market, initial, pct / 100, settings["costs"][key])
        for pct in settings["research"]["etf_weights_pct"]
    }
    curves["active"] = active.equity
    rows = []
    wins = [trade.pnl > 0 for trade in active.trades]
    for name, curve in curves.items():
        underwater = curve < curve.cummax()
        rows.append({
            "start": curve.index[0].date(), "end": curve.index[-1].date(),
            "trade_win": np.mean(wins) if name == "active" and wins else np.nan,
            "strategy": name, "cagr": cagr(curve), "sharpe": sharpe(curve),
            "vol": curve.pct_change().std() * math.sqrt(252),
            "max_drawdown": max_drawdown(curve),
            "active_minus_cagr": cagr(active.equity) - cagr(curve),
            "active_minus_drawdown": max_drawdown(active.equity) - max_drawdown(curve),
            "active_beat_month": period_stats(active.equity, curve, "M")["beat"] if name != "active" else np.nan,
            "active_beat_year": period_stats(active.equity, curve, "Y")["beat"] if name != "active" else np.nan,
            "underwater_days": int(underwater.groupby((~underwater).cumsum()).sum().max()),
            **{f"{prefix}_{k}": v for freq, prefix in [("M", "month"), ("Y", "year")]
               for k, v in period_stats(curve, curves["etf_100"], freq).items()},
        })
    return pd.DataFrame(rows), pd.DataFrame(curves)
