from datetime import date

import pandas as pd
import pytest

from quant_trader.models import ExitReason, Market, Position, Regime, Setup
from quant_trader.strategy.rules import exit_reason, initial_stop, update_stop
from quant_trader.strategy.scoring import rank_candidates
from quant_trader.strategy.selection import matched_setup
from quant_trader.strategy.sizing import has_slot, position_size


@pytest.fixture
def risk(base_settings):
    """預設：初始停損 2×ATR、移動停損 3×ATR、趨勢破壞 2 日。"""
    return base_settings["risk"]


def _position(**overrides) -> Position:
    values = dict(
        ticker="SPY", market=Market.US, shares=10, entry_date=date(2024, 1, 2), entry_price=100.0,
        entry_cost=0.0, initial_stop=90.0, stop_price=90.0, highest_close=100.0, last_price=100.0,
    )
    return Position(**(values | overrides))


def test_rank_treats_missing_factors_as_zero():
    factors = pd.DataFrame({"relative_strength": [0.5, 1.0], "chain": [1.0, -1.0]}, index=["A", "B"])
    ranked = rank_candidates(factors, {"relative_strength": 0.35, "chain": 0.25, "chips": 0.2, "sentiment": 0.2})
    assert ranked.index.tolist() == ["A", "B"]
    assert ranked.loc["A", "score"] == pytest.approx(0.35 * 0.5 + 0.25)


def test_position_size_respects_risk_and_cap(risk):
    assert position_size(100_000, 100, 98, risk) == 150  # 單檔上限 15%
    assert position_size(100_000, 100, 80, risk) == 50  # 風險 1% / 每股 20
    assert position_size(100_000, 100, 101, risk) == 0


def test_has_slot(risk):
    assert has_slot(0, {}, "x", risk)
    assert not has_slot(risk["max_positions"], {}, "x", risk)
    assert not has_slot(0, {"x": risk["max_per_chain"]}, "x", risk)


def test_stop_only_moves_up(risk):
    position = _position(highest_close=120.0, stop_price=100.0)
    assert update_stop(position, 5.0, Regime.RISK_ON, risk) == 105.0
    assert update_stop(position, 10.0, Regime.RISK_ON, risk) == 100.0
    assert update_stop(position, 5.0, Regime.RISK_OFF, risk) == 112.5
    assert initial_stop(100.0, 5.0, risk) == 90.0


def _recent(closes, ma):
    return pd.DataFrame({"close": closes, "ma_short": ma})


def test_exit_reasons(risk):
    assert exit_reason(_position(), _recent([105, 89], [100, 100]), risk) is ExitReason.INITIAL_STOP
    raised = _position(stop_price=95.0)
    assert exit_reason(raised, _recent([105, 94], [90, 90]), risk) is ExitReason.TRAILING_STOP
    assert exit_reason(_position(), _recent([99, 98], [100, 100]), risk) is ExitReason.TREND_BREAK
    old = _position(holding_days=risk["max_holding_days"])
    assert exit_reason(old, _recent([110, 111], [100, 100]), risk) is ExitReason.TIME_STOP
    assert exit_reason(_position(), _recent([110, 111], [100, 100]), risk) is None


def test_disabled_rules_never_fire(risk):
    disabled = {**risk, "trend_break_days": None, "max_holding_days": None}
    old = _position(holding_days=1000)
    assert exit_reason(old, _recent([99, 98], [100, 100]), disabled) is None


def test_matched_setup_follows_configured_order():
    row = pd.Series({"trend_ok": True, "pullback": False, "breakout": True})
    assert matched_setup(row, ["pullback", "breakout"]) is Setup.BREAKOUT
    assert matched_setup(row, ["pullback"]) is None
    assert matched_setup(row, ["pullback", "trend"]) is Setup.TREND


def test_signal_exits_follow_configuration(risk):
    recent = _recent([110, 111], [100, 100]).assign(kd_dead=[False, True], bearish_candle=[False, False])
    assert exit_reason(_position(), recent, {**risk, "exit_signals": ["kd_dead"]}) is ExitReason.KD_DEAD
    assert exit_reason(_position(), recent, {**risk, "exit_signals": ["bearish_candle"]}) is None
    stopped = recent.assign(close=[110, 89])
    assert exit_reason(_position(), stopped, {**risk, "exit_signals": ["kd_dead"]}) is ExitReason.INITIAL_STOP
