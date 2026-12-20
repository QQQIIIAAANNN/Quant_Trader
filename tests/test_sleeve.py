import pandas as pd
import pytest

from quant_trader.backtest.core import settings
from quant_trader.backtest.sleeve import COLUMNS, group_signals, run_sleeve
from quant_trader.execution.paper_core import advance
from quant_trader.portfolio import limits
from research.select_momentum import choose


@pytest.fixture
def cfg():
    days = pd.bdate_range("2010-01-04", periods=6)
    bars = pd.DataFrame(
        dict(open=[90.0, 100.0, 103.0, 104.0, 105.0, 106.0], close=100.0, atr=2.0, volume=100.0), index=days
    )
    return dict(
        settings(),
        market="US",
        calendar=days,
        period=(days[0], days[-1]),
        bars={"A": bars},
        sectors={"A": "finance"},
        regimes=pd.Series("RISK_ON", index=days),
        sleeves=["E1"],
    )


def event(cfg, day=0, action="enter", sleeve="E1", horizon=2):
    d = cfg["calendar"][day]
    return [
        d,
        "US",
        "A",
        sleeve,
        action,
        1.0,
        horizon,
        "rev_yoy_accel",
        "rev_yoy_neg",
        ["id1"],
        d + pd.Timedelta(hours=16),
    ]


def test_event_expiry_cost_and_restart(cfg, tmp_path):
    frame = pd.DataFrame([event(cfg)], columns=COLUMNS)
    r = run_sleeve(frame, cfg)
    assert [f["price"] for f in r.fills] == [100, 104]
    assert r.fills[1]["reason"] == "horizon"
    assert r.fills[1]["pnl"] == pytest.approx(4 * r.fills[0]["shares"] - sum(f["cost"] for f in r.fills))
    groups = group_signals(frame, cfg)
    for day in cfg["calendar"]:
        account = advance(tmp_path / "acct.json", cfg, groups, day)
    assert account["fills"] == r.fills
    assert advance(tmp_path / "acct.json", cfg, groups, day) == account


def test_invalidated_or_late(cfg):
    frame = pd.DataFrame([event(cfg, horizon=20), event(cfg, 1, "exit")], columns=COLUMNS)
    result = run_sleeve(frame, cfg)
    assert result.fills[-1]["price"] == 103 and result.fills[-1]["reason"] == "rev_yoy_neg"
    frame.loc[0, "as_of"] = pd.Timestamp("2010-01-05 09:30")
    with pytest.raises(ValueError, match="as_of"):
        run_sleeve(frame, cfg)


def test_brakes_and_unfilled_exit(cfg):
    params = cfg["portfolio"]
    assert limits(params, ["M"], 0.6, 0.1) == ({"M": 0.3}, 0.5, False)
    assert limits(params, ["M"], 0.6, 0.2)[-1]
    cfg["bars"]["A"].iloc[3, 0] = float("nan")
    assert run_sleeve(pd.DataFrame([event(cfg)], columns=COLUMNS), cfg).fills[-1]["price"] == 105


def test_select_in_sample_only():
    rows = [
        dict(method=m, profile="standard", market=market, period=period, sharpe=score)
        for market in ("TW", "US")
        for m, period, score in [("a", "IS", 1.0), ("b", "IS", 0.9), ("b", "OOS", 100.0)]
    ]
    assert choose(rows) == ("a", "standard")
