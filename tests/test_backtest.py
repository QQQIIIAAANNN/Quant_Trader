import math
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from conftest import make_ohlcv
from quant_trader.backtest.costs import trade_cost
from quant_trader.backtest.dataset import build_market_data
from quant_trader.backtest.engine import simulate
from quant_trader.backtest.sweep import apply_overrides, expand_grid, run_sweep
from quant_trader.backtest.metrics import buy_and_hold, max_drawdown, summarize
from quant_trader.models import ExitReason, Market, Regime, Side, Trade


def test_tw_costs(etf_profile):
    tw = etf_profile[0]["costs"]["tw"]
    small_buy = trade_cost(Market.TW, Side.BUY, 100, 10, tw)
    assert small_buy == pytest.approx(20 + 1000 * tw["slippage"])  # 最低手續費
    etf_sell = trade_cost(Market.TW, Side.SELL, 100, 1000, tw, is_etf=True)
    stock_sell = trade_cost(Market.TW, Side.SELL, 100, 1000, tw, is_etf=False)
    assert stock_sell - etf_sell == pytest.approx(100_000 * (tw["tax_stock"] - tw["tax_etf"]))


def test_us_costs(etf_profile):
    us = etf_profile[0]["costs"]["us"]
    assert trade_cost(Market.US, Side.SELL, 100, 10, us) == pytest.approx(1000 * us["slippage"])


def test_metrics_on_known_series():
    days = pd.to_datetime(["2020-01-01", "2021-01-01", "2022-01-01"])
    equity = pd.Series([100.0, 50.0, 121.0], index=days)
    assert max_drawdown(equity) == pytest.approx(-0.5)
    win = Trade("A", Market.US, 1, date(2020, 1, 1), 10, date(2020, 2, 1), 20, ExitReason.TIME_STOP, 0, 10)
    loss = Trade("A", Market.US, 1, date(2020, 1, 1), 10, date(2020, 2, 1), 5, ExitReason.INITIAL_STOP, 0, 4)
    stats = summarize(equity, [win, loss])
    assert stats["cagr"] == pytest.approx(0.1, abs=1e-3)
    assert stats["win_rate"] == 0.5 and stats["profit_factor"] == 2.0 and stats["avg_holding_days"] == 7
    assert buy_and_hold(pd.Series([10.0, 20.0]), 100).tolist() == [100.0, 200.0]


@pytest.fixture
def synthetic_data(etf_profile):
    """長期上漲（帶週期性回檔與隨機爆量）後崩跌，套用到所有標的。"""
    settings, universe = etf_profile
    rng = np.random.default_rng(0)
    n = 500
    trend = np.r_[np.linspace(100, 220, 420), np.linspace(220, 150, 80)]
    closes = trend * (1 + 0.05 * np.sin(np.arange(n) / 6)) * (1 + rng.normal(0, 0.005, n))
    volume = np.where(rng.random(n) < 0.15, 3e6, 1e6)
    tickers = ["SPY", "QQQ", "^TWII", "0050.TW", "006208.TW", "^VIX", "TWD=X"]
    bars = {t: make_ohlcv(closes, volume=volume) for t in tickers}
    days = bars["SPY"].index
    macro = {
        "vix": pd.Series(15.0, index=days),
        "usdtwd": pd.Series(30.0, index=days),
        "us2y": pd.Series(2.0, index=days),
        "fed_funds": pd.Series(2.0, index=days),
    }
    return {m: build_market_data(m, bars, macro, settings, universe) for m in Market}, settings


@pytest.mark.parametrize("market", list(Market))
def test_simulate_trades_without_lookahead(synthetic_data, market):
    dataset, settings = synthetic_data
    data = dataset[market]
    start, end = data.calendar[210], data.calendar[-1]
    result = simulate(data, settings, start, end, 100_000)

    assert result.trades, "合成走勢應至少產生一筆交易"
    for trade in result.trades:
        bars = data.bars[trade.ticker]
        entry_day = pd.Timestamp(trade.entry_date)
        signal_day = data.calendar[data.calendar.get_loc(entry_day) - 1]
        assert trade.entry_price == bars.at[entry_day, "open"]
        assert bars.at[signal_day, "trend_ok"]
        assert trade.exit_date > trade.entry_date
    assert (result.exposure <= 1.0 + 1e-9).all()
    assert result.equity.min() > 0

    again = simulate(data, settings, start, end, 100_000)
    pd.testing.assert_series_equal(result.equity, again.equity)


def test_risk_off_blocks_new_entries(synthetic_data):
    dataset, settings = synthetic_data
    data = dataset[Market.US]
    risk_off = pd.Series(Regime.RISK_OFF, index=data.calendar, dtype=object)
    result = simulate(replace(data, regime=risk_off), settings, data.calendar[210], data.calendar[-1], 100_000)
    assert not result.trades and math.isclose(result.equity.iloc[-1], 100_000)


def test_expand_grid_and_overrides(etf_profile):
    combos = expand_grid({"risk.a": [1, 2], "risk.b": [None]})
    assert combos == [{"risk.a": 1, "risk.b": None}, {"risk.a": 2, "risk.b": None}]
    with pytest.raises(ValueError):
        expand_grid({"technical.ma_short": [10]})
    merged = apply_overrides(etf_profile[0], {"risk.max_holding_days": None})
    assert merged["risk"]["max_holding_days"] is None
    assert merged["risk"]["initial_stop_atr"] == etf_profile[0]["risk"]["initial_stop_atr"]


def test_run_sweep_ranks_by_mean_sharpe(synthetic_data):
    dataset, settings = synthetic_data
    calendar = dataset[Market.US].calendar
    table = run_sweep(dataset, settings, {"risk.trend_break_days": [2, None]}, calendar[210], calendar[-1])
    assert len(table) == 2
    assert table["mean_sharpe"].is_monotonic_decreasing
