import math
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from quant_trader.backtest.costs import trade_cost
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
    merged = apply_overrides(etf_profile[0], {"risk.max_holding_days": None, "regime.exposure_cap.NEUTRAL": 1.0})
    assert merged["risk"]["max_holding_days"] is None
    assert merged["risk"]["initial_stop_atr"] == etf_profile[0]["risk"]["initial_stop_atr"]
    assert merged["regime"]["exposure_cap"] == {**etf_profile[0]["regime"]["exposure_cap"], "NEUTRAL": 1.0}


def test_run_sweep_rebuilds_signals_per_combo(etf_profile, synthetic_raw):
    settings, universe = etf_profile
    calendar = synthetic_raw.bars["SPY"].index
    grid = {"technical.setups": [["breakout"], ["trend"]], "risk.trend_break_days": [2, None]}
    table = run_sweep(synthetic_raw, settings, universe, grid, calendar[210], calendar[-1])
    assert len(table) == 4
    assert table["mean_sharpe"].is_monotonic_decreasing
    trades = table.groupby(table["technical.setups"].map(tuple))["us_trade_count"].max()
    assert trades[("trend",)] > trades[("breakout",)], "trend 型態不等型態確認，交易應較多"


def test_account_starts_when_instrument_is_listed(synthetic_data):
    dataset, settings = synthetic_data
    data = dataset[Market.TW]
    late = data.bars["0050.TW"].copy()
    late.loc[late.index < data.calendar[300], "close"] = math.nan
    shifted = replace(data, bars={"0050.TW": late})
    result = simulate(shifted, settings, data.calendar[0], data.calendar[-1], 100_000)
    assert result.equity.index[0] == data.calendar[300]


def test_chain_filter_can_be_disabled(synthetic_data):
    dataset, settings = synthetic_data
    data = dataset[Market.TW]
    weak_chain = {t: pd.Series(-1.0, index=data.calendar) for t in data.bars}
    weak = replace(data, chain=weak_chain)
    start, end = data.calendar[210], data.calendar[-1]
    with_filter = apply_overrides(settings, {"supply_chain.min_strength": 0.0})
    assert not simulate(weak, with_filter, start, end, 100_000).trades
    no_filter = apply_overrides(settings, {"supply_chain.min_strength": None})
    assert simulate(weak, no_filter, start, end, 100_000).trades


def test_filters_must_all_hold(synthetic_data):
    dataset, settings = synthetic_data
    data = dataset[Market.US]
    no_momentum = {t: bars.assign(macd_ok=False) for t, bars in data.bars.items()}
    start, end = data.calendar[210], data.calendar[-1]
    gated = apply_overrides(settings, {"technical.filters": ["trend", "macd"]})
    assert simulate(data, gated, start, end, 100_000).trades
    assert not simulate(replace(data, bars=no_momentum), gated, start, end, 100_000).trades


def _order(ticker, market):
    from quant_trader.models import Candidate, PlannedEntry, Setup

    return PlannedEntry(Candidate(ticker, market, Setup.TREND, 1, .1, "index"), Regime.RISK_ON)


@pytest.mark.parametrize("limit", ["max_positions", "max_per_chain"])
def test_suspended_exit_does_not_free_a_slot(synthetic_data, limit):
    from quant_trader.backtest.engine import Account, step_day

    dataset, settings = synthetic_data
    data = dataset[Market.US]
    settings["risk"][limit] = 1
    first, blocked, resumed = data.calendar[230:233]
    account = Account(Market.US, 10_000, pending_entries=[_order("SPY", Market.US)])
    settings["risk"]["max_position_pct"] = .25
    step_day(account, data, first, settings)
    account.pending_exits["SPY"] = ExitReason.TRAILING_STOP
    account.pending_entries = [_order("QQQ", Market.US)]
    data.bars["SPY"].at[blocked, "volume"] = 0
    assert not step_day(account, data, blocked, settings)
    assert list(account.positions) == list(account.pending_exits) == ["SPY"]
    assert step_day(account, data, resumed, settings)[0].ticker == "SPY"
    assert "SPY" not in account.positions


def test_small_order_respects_minimum_commission(synthetic_data):
    from quant_trader.backtest.engine import Account, step_day

    dataset, settings = synthetic_data
    data = dataset[Market.TW]
    day = data.calendar[220]
    data.bars["0050.TW"].at[day, "open"] = 100.
    for cash, expected in [(105., 0), (205., 1)]:
        account = Account(Market.TW, cash, pending_entries=[_order("0050.TW", Market.TW)])
        step_day(account, data, day, settings)
        assert sum(f.shares for f in account.fills) == expected
        assert account.cash >= 0


def test_missing_open_is_not_replaced_by_future_close(synthetic_raw, etf_profile):
    from quant_trader.backtest.allocation import passive_curve
    from quant_trader.data.market import clean_ohlcv

    raw = synthetic_raw.bars["SPY"].head(4).copy()
    raw.iloc[1, 0] = 0.
    raw.at[raw.index[2], "volume"] = 0.
    bars = clean_ohlcv(raw)
    assert pd.isna(bars.open.iloc[1])
    curve = passive_curve(bars, Market.US, 10000, 1, etf_profile[0]["costs"]["us"])
    assert (curve.iloc[:3] == 10000).all()
    assert curve.iloc[3] != 10000


def test_risk_off_and_suspensions_prevent_scans(synthetic_data):
    from quant_trader.strategy.scan import scan_market

    dataset, settings = synthetic_data
    data = dataset[Market.TW]
    day = next(d for d in data.calendar if not scan_market(data, d, settings, 10000).empty)
    data.regime.at[day] = Regime.RISK_OFF
    assert scan_market(data, day, settings, 10000).empty
    data.regime.at[day] = Regime.RISK_ON
    data.bars["0050.TW"].at[day, "volume"] = 0
    assert scan_market(data, day, settings, 10000).empty


def test_chip_score_needs_consecutive_market_days(synthetic_raw, etf_profile):
    from quant_trader.backtest.dataset import build_dataset

    settings, universe = etf_profile
    settings["chips"]["enabled"] = True
    days = synthetic_raw.bars["0050.TW"].index
    synthetic_raw.flows["0050.TW"] = pd.DataFrame(
        {"foreign_net": 1., "trust_net": 1.}, index=days.delete(6)
    )
    chips = build_dataset(synthetic_raw, settings, universe)[Market.TW].chips["0050.TW"]
    assert chips.iloc[6] == chips.iloc[12] == 1
    assert (chips.iloc[7:12] == 0).all()


def test_zero_volume_cannot_compress_atr(synthetic_raw, etf_profile):
    from quant_trader.backtest.dataset import build_dataset

    settings, universe = etf_profile
    bars = synthetic_raw.bars["0050.TW"]
    blocked = bars.index[220:230]
    bars.loc[blocked, "volume"] = 0
    result = build_dataset(synthetic_raw, settings, universe)[Market.TW].bars["0050.TW"]
    assert result.loc[blocked, "atr"].isna().all()
    synthetic_raw.bars["0050.TW"] = bars.drop(blocked)
    reference = build_dataset(synthetic_raw, settings, universe)[Market.TW].bars["0050.TW"]
    pd.testing.assert_series_equal(result.atr, reference.atr)
