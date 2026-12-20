import pandas as pd
import pytest
from quant_trader.strategy.event import (
    candidates,
    revenue,
    dividends,
    earnings,
    qualifies,
)
from research.events.study import study, payout_cost, select


def test_revenue():
    dates = pd.date_range("2010-01-01", periods=16, freq="ME")
    frame = pd.DataFrame(
        dict(
            symbol="X",
            period=dates,
            available_at=dates.tz_localize("Asia/Taipei"),
            source_id=range(16),
            revenue=[100] * 15 + [120],
        )
    )
    assert {r["rule"] for r in revenue(frame)} == {"E1_accel", "E1_high", "E1_positive"}
    assert not list(revenue(frame.drop(3)))[-1]["rule"] == "E1_positive"


def test_returns():
    index = pd.bdate_range("2015-01-01", periods=15)
    bars = pd.DataFrame(dict(open=100, close=range(100, 115)), index=index)
    row = dict(
        rule="E1_high",
        days=5,
        symbol="X",
        season="all",
        stamp=pd.Timestamp("2015-01-04 22:00", tz="Asia/Taipei"),
        source_id="a",
    )
    rows = [row, dict(row, stamp=row["stamp"] + pd.Timedelta(days=1))]
    result = study(rows, {"X": bars, "Y": bars.assign(close=100)}, "TW")
    assert result.iloc[0].events == 2 and result.iloc[0].nonoverlap == 1
    assert 0.05 < result.iloc[0].net < 0.065
    assert len(select(result)) == 1
    assert candidates(rows, "TW", index).iloc[0].date == index[1]
    assert not qualifies(dict(sharpe=1), dict(sharpe=0.69, cagr=0.1))


def test_dividend():
    index = pd.bdate_range("2015-01-01", periods=30)
    bars = pd.DataFrame(
        dict(raw_close=[100] * 21 + [90, 98, 100] + [99] * 6), index=index
    )
    frame = pd.DataFrame(
        [
            dict(
                period=index[21],
                symbol="X",
                source_id="a",
                available_at=index[21].tz_localize("Asia/Taipei"),
            )
        ]
    )
    rows = list(dividends(frame, bars))
    assert len(rows) == 3 and rows[0]["stamp"].date() == index[23].date()
    frame["announced_at"] = index[0].tz_localize("Asia/Taipei")
    assert len(list(dividends(frame, bars))) == 6
    assert payout_cost(20000, 0.1) == pytest.approx(2422)
    assert payout_cost(19999, 0) == 0


def test_earnings():
    d = pd.date_range("2011", periods=9, freq="QE")
    rows = pd.DataFrame(
        dict(
            symbol="X",
            source_id=range(9),
            period=d,
            available_at=d.tz_localize("UTC"),
            EPS=[1, 1, 1, 1, 2, 3, 2, 3, 5],
        )
    )
    assert len(list(earnings(rows, "TW"))) == 3
    assert not list(earnings(rows, "US"))


def test_sleeve_roundtrip(tmp_path, monkeypatch):
    from quant_trader.backtest.core import settings
    from quant_trader.backtest.sleeve import run_sleeve
    from quant_trader.strategy import candidates as files
    from quant_trader.strategy.event import write_candidates

    days = pd.bdate_range("2010-01-04", periods=6)
    bars = pd.DataFrame(
        dict(open=100.0, close=100.0, atr=2.0, volume=100.0), index=days
    )
    cfg = dict(
        settings(),
        market="TW",
        calendar=days,
        period=(days[0], days[-1]),
        bars={"X": bars},
        sectors={"X": "a"},
        regimes=pd.Series("RISK_ON", index=days),
    )
    entry = dict(
        symbol="X",
        rule="E1_high",
        days=20,
        stamp=days[0].tz_localize("Asia/Taipei") + pd.Timedelta(hours=23),
        source_id="abc",
    )
    exit_row = dict(entry, stamp=entry["stamp"] + pd.Timedelta(days=1), action="exit")
    frame = candidates([entry, exit_row], "TW", days)
    monkeypatch.setattr(files, "resolve_path", lambda _: tmp_path)
    write_candidates(frame, {"sharpe": 1}, {"sharpe": 0.5, "cagr": 0.01}, days)
    assert not list(tmp_path.glob("E1/*"))
    write_candidates(frame, {"sharpe": 1}, {"sharpe": 0.7, "cagr": 0.01}, days)
    assert len(list(tmp_path.glob("E1/*"))) == len(days)
    result = run_sleeve(files.read_events("TW", "E1", days[0], days[-1], tmp_path), cfg)
    assert result.fills[-1]["reason"] == "rev_yoy_neg"


def test_v1_daily_before_open():
    from research.events.daily import build, current_window

    dates = pd.date_range("2024-10-01", periods=14, freq="ME")
    stamps = (
        dates + pd.Timedelta(days=10, hours=23, minutes=59, seconds=59)
    ).tz_localize("Asia/Taipei")
    rows = pd.DataFrame(
        dict(
            kind="MonthRevenue",
            period=dates,
            symbol="X",
            available_at=stamps,
            source_id=range(14),
            revenue=[100] * 13 + [105],
        )
    )
    assert build(rows, "2025-12-10 18:00").empty
    result = build(rows, "2025-12-11 06:30")
    assert result.iloc[0].thesis == "E1_positive" and result.iloc[0].horizon_days == 5
    assert result.iloc[0].date == pd.Timestamp("2025-12-10")
    with pytest.raises(ValueError):
        current_window("2025-12-11 09:00")
