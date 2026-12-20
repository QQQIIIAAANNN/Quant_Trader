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
