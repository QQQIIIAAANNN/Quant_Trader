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


def test_independent_lots_shared_cap_and_exit(cfg):
    from quant_trader.backtest.sleeve import run_portfolio

    cfg["sleeves"] = ["M", "E1"]
    cfg["portfolio"]["target_atr"] = 0.006
    cfg["bars"]["A"]["open"] = 100.0
    cfg["portfolio"]["symbol_cap"] = 0.18
    frame = pd.DataFrame(
        [event(cfg, horizon=30), event(cfg, sleeve="M", horizon=30), event(cfg, 1, "exit")], columns=COLUMNS
    )
    r = run_portfolio(frame, cfg)
    assert [f["side"] for f in r.fills] == ["BUY", "BUY", "SELL"]
    assert {f["sleeve"] for f in r.fills[:2]} == {"M", "E1"}
    assert 0.17 < sum(f["shares"] * 100 for f in r.fills[:2]) / 30000 <= 0.18
    assert set(r.positions) == {"M/A"} and r.fills[-1]["sleeve"] == "E1"


def test_unused_quota_and_sector_cap(cfg):
    from quant_trader.backtest.sleeve import run_portfolio
    from quant_trader.portfolio import weights

    cfg["sleeves"] = ["M", "V", "E1", "E2"]
    cfg["portfolio"].update(target_atr=0.05, symbol_cap=1.0, sector_cap=1.0)
    assert weights(cfg["sleeves"], cfg["portfolio"]) == {"M": 1 / 3, "V": 1 / 3, "E1": 1 / 6, "E2": 1 / 6}
    frame = pd.DataFrame([event(cfg, horizon=30)], columns=COLUMNS)
    assert 0.15 < run_portfolio(frame, cfg).exposure.iloc[1] <= 1 / 6
    cfg["portfolio"]["sector_cap"] = 0.1
    assert 0.09 < run_portfolio(frame, cfg).exposure.iloc[1] <= 0.1


def test_reviews_only_reduce_after_cutoff(cfg, tmp_path):
    from quant_trader.portfolio import read_reviews

    days = cfg["calendar"]
    frame = pd.DataFrame([event(cfg, horizon=30)], columns=COLUMNS)
    original = run_sleeve(frame, cfg).fills[0]["shares"]
    row = dict(symbol="A", sleeve="E1", confidence=0.9, model="local", prompt_version="test")
    path = tmp_path / "US_2010-01-04.parquet"
    for verdict, reason in (("reduce", "adverse"), ("veto", "invalidated"), ("reduce", "intact")):
        pd.DataFrame([dict(row, verdict=verdict, reason_code=reason)]).to_parquet(path)
        assert not read_reviews("US", days, "2010-01-04", tmp_path)
        cfg["reviews"] = read_reviews("US", days, "2010-01-03", tmp_path)
        fills = run_sleeve(frame, cfg).fills
        if verdict == "veto":
            assert not fills
        elif reason == "intact":
            assert fills[0]["shares"] == original
        else:
            assert fills[0]["shares"] == pytest.approx(original / 2, abs=1)
    cfg["reviews"] = {d: {"E1/A": "reduce"} for d in days[1:]}
    assert len(run_sleeve(frame, cfg).fills) == 2


def test_same_paper_version_cannot_change_parameters(cfg, tmp_path):
    days = cfg["calendar"]
    path = tmp_path / "v1" / "US.json"
    advance(path, cfg, {}, days[0])
    cfg["portfolio"]["sector_cap"] = 0.1
    with pytest.raises(ValueError, match="升版"):
        advance(path, cfg, {}, days[1])
    assert advance(tmp_path / "v2" / "US.json", cfg, {}, days[1])["cash"] == 30000


def test_paper_reads_only_closed_signals(cfg, tmp_path, monkeypatch):
    from quant_trader.execution.paper_core import run_market
    from quant_trader.strategy import candidates, momentum

    days = pd.bdate_range("2026-12-10", periods=6)
    cfg["calendar"] = days
    cfg["bars"]["A"].index = days
    cfg["regimes"].index = days
    fake = pd.DataFrame([event(cfg, 0, horizon=20), event(cfg, 2, "exit")], columns=COLUMNS)
    monkeypatch.setattr(candidates, "resolve_path", lambda name: tmp_path / name)
    monkeypatch.setattr(momentum, "candidates", lambda *args: fake.iloc[:0])
    candidates.publish(fake, "US", "E1", days)
    paper = dict(version=1, momentum="monthly", sleeves={"US": ["M", "E1"]})

    def run(d):
        return run_market(cfg, paper, d.tz_localize("America/New_York"), tmp_path, dry_run=True)

    first = run(days[1] + pd.Timedelta(hours=13))
    assert len(first["pending"]) == 1 and not first["fills"]
    later = run(days[4] + pd.Timedelta(hours=17))
    assert [f["side"] for f in later["fills"]] == ["BUY", "SELL"]
    assert later["fills"][1]["day"] == str(days[3].date())
    assert len(later["history"]) == 5


def test_drawdown_brake_releases_after_peak_leaves_window():
    from quant_trader.backtest.sleeve import recent_peak

    account = dict(peak=100.0, history=[dict(equity=e) for e in [100.0, 80.0, 80.0, 80.0]])
    assert recent_peak(account, {}) == 100.0
    assert recent_peak(account, {"peak_window": 4}) == 100.0
    assert recent_peak(account, {"peak_window": 3}) == 80.0
