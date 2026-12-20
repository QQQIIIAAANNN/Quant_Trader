"""量化判讀和模型是否相互獨立。"""
import json

import numpy as np
import pandas as pd
import pytest

from quant_trader.backtest.dataset import build_market_data
from quant_trader.config import load_profile, tradable_tickers
from quant_trader.models import Market, Regime
from quant_trader.strategy.scan import scan_market
from research.kronos import chart, context
from research.kronos.screen import _environment, _macro_dates, explain, screen


def sample():
    params, universe = load_profile("stocks")
    dates = pd.bdate_range("2024-01-02", periods=350)
    close = np.linspace(100, 170, len(dates))
    frame = pd.DataFrame(dict(open=close, high=close+1, low=close-1, close=close, volume=1e6), index=dates)
    bars = {t: frame.copy() for t in [*tradable_tickers(universe), "^TWII", "SPY", "0050.TW"]}
    macro = {k: pd.Series(15., index=dates) for k in ["vix", "us2y", "usdtwd"]}
    flows = {"2330.TW": pd.DataFrame(dict(foreign_net=1., trust_net=1.), index=dates)}
    return params, universe, bars, macro, flows


def test_explanation_matches_strategy_and_risk_gate():
    params, universe, bars, macro, flows = sample()
    data = build_market_data(Market.TW, bars, macro, params, universe, flows)
    day = data.calendar[-1]
    data.regime.at[day] = Regime.RISK_ON
    target = data.bars["2330.TW"]
    target.loc[day, ["macd_ok", "breakout"]] = True
    details = explain(data, day, params, universe, "stocks", flows)
    expected = scan_market(data, day, params, 1e6)
    ranked = sorted((r["candidate"], symbol) for symbol, r in details.items() if r["candidate"])
    assert [symbol for _, symbol in ranked] == list(expected.ticker)
    assert details["2330.TW"]["setup"] == "放量突破"
    data.regime.at[day] = Regime.RISK_OFF
    frozen = explain(data, day, params, universe, "stocks", flows)["2330.TW"]
    assert frozen["candidate"] is None and "總經限制開倉" in frozen["reasons"]


def test_taiwan_signal_cannot_use_same_day_us_leaders_or_institutional_flows():
    params, universe, bars, macro, flows = sample()
    day = bars["SPY"].index[-1]
    def current():
        data = build_market_data(Market.TW, bars, macro, params, universe, flows)
        return explain(data, day, params, universe, "stocks", flows)
    original = current()
    for leader in universe["chains"]["ai_server"]["leaders"]:
        bars[leader].at[day, "close"] *= .5
    flows["2330.TW"].loc[day] = -100
    assert original["2330.TW"]["chip"] == 1.
    assert original == current()
    flows["2330.TW"] = flows["2330.TW"].drop(bars["SPY"].index[-2])
    assert current()["2330.TW"]["chip"] is None


def test_macro_date_lag_and_partial_markets(tmp_path):
    _, _, bars, macro, _ = sample()
    day = bars["SPY"].index[-1]
    assert _macro_dates(Market.US, day, macro)["vix"] == str(day.date())
    assert _macro_dates(Market.TW, day, macro)["vix"] == str(bars["SPY"].index[-2].date())
    with pytest.raises(ValueError, match="資料不足"):
        _macro_dates(Market.US, day + pd.Timedelta(days=15), macro)
    assert screen({"SPY": bars["SPY"]}, {Market.US: day}, tmp_path) == {}


def test_export_never_includes_replay_or_model_values(tmp_path):
    item = dict(market="US", name="test", live=dict(day="2026-01-05", last=100, momentum=.2, liquid=True,
                trend=True, D={"20": -999}), replay=dict(actual=999))
    chart.render(dict(entries={"SPY": item}, generated="2026-01-06"), tmp_path)
    snapshot = json.loads((tmp_path / "forecast_screen.json").read_text())
    assert snapshot["rows"][0]["signals"] is None
    assert "999" not in json.dumps(snapshot)


def test_tw_close_does_not_fill_next_us_macro_cache(monkeypatch, tmp_path):
    _, universe, bars, _, _ = sample()
    earlier, day = bars["SPY"].index[-2:]
    requests = []

    def quotes(tickers, start, end, folder):
        assert folder == tmp_path / str(end) / "macro"
        requests.append((tickers, end))
        return {t: bars["SPY"].loc[:pd.Timestamp(end)] for t in tickers}

    monkeypatch.setattr("research.kronos.screen.fetch_many", quotes)
    monkeypatch.setattr("research.kronos.screen.fetch_fred",
                        lambda name, start, end: bars["SPY"].close.loc[:pd.Timestamp(end)])
    days = {Market.TW: day, Market.US: earlier}
    _, tw, first = _environment(universe, days, tmp_path)
    assert tw.index[-1] == day
    assert all(s.index[-1] == earlier for s in first.values())
    assert not (tmp_path / str(day.date()) / "macro" / "DGS2.parquet").exists()
    days[Market.US] = day
    _, _, second = _environment(universe, days, tmp_path)
    assert all(s.index[-1] == day for s in second.values())
    assert requests[1] == (["^VIX", "TWD=X"], earlier.date())


def test_delayed_flows_still_inform_strategy_without_caching(monkeypatch, tmp_path):
    _, _, bars, macro, flows = sample()
    day = bars["SPY"].index[-1]
    previous = flows["2330.TW"].iloc[:-1].assign(dealer_net=1.)
    monkeypatch.setattr(context, "ROOT", tmp_path)
    monkeypatch.setattr(context, "fetch_institutional_flows", lambda *_: previous)
    raw, summary = context.flows_for("2330.TW", day)
    assert summary is None and not list(tmp_path.rglob("*.parquet"))
    monkeypatch.setattr("research.kronos.screen._environment", lambda *_: ("^TWII", bars["^TWII"], macro))
    result = screen(bars, {m: day for m in Market}, tmp_path, {"2330.TW": raw})
    assert result["2330.TW"]["chip"] == 1
    assert result["2330.TW"]["chip_day"] == str(previous.index[-1].date())
    assert result["2382.TW"]["chip"] is None


@pytest.mark.parametrize("defect", ["missing", "short", "no_volume"])
def test_price_gaps_stop_only_the_incomplete_group(monkeypatch, tmp_path, defect):
    _, _, bars, macro, _ = sample()
    day = bars["SPY"].index[-1]
    monkeypatch.setattr("research.kronos.screen._environment", lambda *_: ("^TWII", bars["^TWII"], macro))
    if defect == "missing":
        bars["2330.TW"] = bars["2330.TW"].iloc[:-1]
    elif defect == "short":
        bars["2330.TW"] = bars["2330.TW"].tail(40)
    else:
        bars["2330.TW"].at[day, "volume"] = 0
    result = screen(bars, {m: day for m in Market}, tmp_path)
    assert "2330.TW" not in result and "2317.TW" not in result
    assert "NVDA" in result
