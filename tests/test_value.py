import pandas as pd
import pytest

from quant_trader.strategy import value
from quant_trader.backtest.core import settings
from quant_trader.backtest.sleeve import run_sleeve


def fake_history():
    records = []

    def add(kind, period, **data):
        records.append(
            dict(
                symbol="A",
                kind=kind,
                period=period,
                source_id=str(len(records)),
                available_at=period.tz_localize("Asia/Taipei") + pd.Timedelta(hours=23),
                **data,
            )
        )

    for i, d in enumerate(pd.bdate_range("2009-03-01", "2010-05-17")):
        add("PER", d, PER=400 - i, PBR=(400 - i) / 100, dividend_yield=5.0)
    for i, d in enumerate(pd.date_range("2009-03-31", "2010-03-31", freq="QE")):
        add("FinancialStatements", d, NetIncome=10.0)
        add("BalanceSheet", d, Equity=60.0, TotalAssets=100.0, Liabilities=40.0)
        add(
            "CashFlowsStatement",
            d,
            CashFlowsFromOperatingActivities=12 * d.quarter,
            PropertyAndPlantAndEquipment=-2 * d.quarter,
        )
    for d in pd.date_range("2009-01-31", "2010-04-30", freq="ME"):
        add("MonthRevenue", d, revenue=100 if d.year == 2009 else 50)
    add("PER", pd.Timestamp("2010-05-18"), PER=999, PBR=999, dividend_yield=0.0)
    return pd.DataFrame(records)


def test_quarterly_point_in_time_and_trap(monkeypatch):
    history = fake_history()
    monkeypatch.setattr(value.fundamentals, "load", lambda market, symbols, as_of: history)
    days = pd.bdate_range("2009-01-01", "2010-05-20")
    bars = pd.DataFrame({"close": range(len(days), 0, -1)}, index=days)
    features = value.evaluate(dict(calendar=days, bars={"A": bars}, market="TW"))
    f = features.iloc[-1]
    assert f.date == pd.Timestamp("2010-05-17")
    assert f.fcf == 10 and f.roe_std == 0 and f.quality == 5 and f.debt == 0.4
    assert f.pe < 0.01 and f.pb < 0.01 and f.trap and f.dividend_yield == 5
    assert value.candidates(features).iloc[-1].action == "hold"
    assert value.candidates(features, False).iloc[-1].action == "enter"
    assert value.candidates(features.assign(quality=3)).iloc[-1].invalidation == "quality_drop"
    assert value.candidates(features.assign(pb=0.8)).iloc[-1].action == "exit"
    monthly = history[history.kind == "MonthRevenue"]
    assert not value.declining(monthly.iloc[:-1], f.date)


@pytest.mark.parametrize("early", [True, False])
def test_min_and_max_holding(early):
    days = pd.bdate_range("2010-05-17", "2011-06-01")
    bars = pd.DataFrame(dict(open=100.0, close=100.0, atr=4.0), index=days)
    cfg = dict(
        settings(),
        market="US",
        calendar=days,
        period=(days[0], days[-1]),
        bars={"A": bars},
        regimes=pd.Series("RISK_ON", index=days),
        sectors={"A": "one"},
    )
    rows = [
        dict(
            date=d,
            market="US",
            symbol="A",
            pe=pe,
            pb=0.1,
            quality=5,
            trap=False,
            dividend_yield=2,
            source_ids=[],
            as_of=d,
        )
        for d, pe in zip([days[0], days[20]], [0.1, 0.9])
    ]
    result = run_sleeve(value.candidates(pd.DataFrame(rows if early else rows[:1])), cfg)
    assert result.fills[-1]["day"] == ("2010-08-19" if early else "2011-05-19")


def test_daily_files(tmp_path):
    from quant_trader.strategy.candidates import publish, read_events
    from quant_trader.backtest.sleeve import COLUMNS

    days = pd.bdate_range("2010-05-17", periods=2)
    frame = pd.DataFrame(
        [[days[0], "TW", "A", "V", "enter", 0.8, 252, "pe_pb_low", "value_review", ["a"], days[0]]],
        columns=COLUMNS,
    )
    publish(frame, "TW", "V", days, tmp_path)
    assert len(list(tmp_path.glob("V/*.parquet"))) == 2
    assert read_events("TW", "V", *days, tmp_path).symbol.tolist() == ["A"]
