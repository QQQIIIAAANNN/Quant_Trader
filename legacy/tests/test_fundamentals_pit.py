import pandas as pd
import pytest

from quant_trader.data import fundamentals as f
from quant_trader.data.filings import dates


def test_taiwan(tmp_path, monkeypatch):
    monkeypatch.setattr(f, "ROOT", tmp_path)
    folder = tmp_path / "TW" / "2330.TW"
    folder.mkdir(parents=True)
    month = f.taiwan(
        "2330.TW",
        "MonthRevenue",
        [dict(date="2020-01-01", revenue_year=2019, revenue_month=12, revenue=2)],
        {},
    )
    month.to_parquet(folder / "m.parquet")
    stamp = f.local("2020-01-10 23:59:59")
    assert month.available_at.iloc[0] == stamp
    for offset in [-1000000, -1, 0, 1, 5000]:
        cutoff = stamp + pd.Timedelta(seconds=offset)
        result = f.load("TW", ["2330.TW"], cutoff.tz_convert("UTC"))
        assert len(result) == int(offset >= 0)
        assert (result.available_at <= cutoff).all()
    report = [dict(date="2019-03-31", type="EPS", value=1)]
    fallback = f.taiwan("X", "FinancialStatements", report, {}).available_at.iloc[0]
    assert fallback == f.local("2019-05-15 23:59:59")
    row = dict(
        end=pd.Timestamp("2019-03-31"),
        available=pd.Timestamp("2019-05-02"),
        original=True,
    )
    assert (
        f.taiwan("X", "FinancialStatements", report, dates([row]))
        .available_at.iloc[0]
        .day
        == 2
    )
    assert f.taiwan(
        "X", "FinancialStatements", report, dates([row, dict(row, original=False)])
    ).empty


@pytest.mark.parametrize(
    "end,day",
    [
        ("03-31", "2014-05-15"),
        ("06-30", "2014-08-14"),
        ("09-30", "2014-11-14"),
        ("12-31", "2015-03-31"),
    ],
)
def test_deadline(end, day):
    assert f.deadline(pd.Timestamp("2014-" + end)) == pd.Timestamp(day)


def test_sec():
    item = dict(
        accn="a",
        start="2020-01-01",
        end="2020-03-31",
        val=6,
        form="10-Q",
        filed="2020-04-20",
    )
    raw = {
        "facts": {
            "us-gaap": {
                "EarningsPerShareDiluted": {
                    "units": {
                        "USD/shares": [
                            item,
                            dict(item, accn="b", val=7, filed="2020-09-01"),
                        ]
                    }
                }
            }
        }
    }
    rows = f.companyfacts("X", raw, {"a": "2020-04-20T21:00:00Z"})
    assert rows.iloc[0].available_at == f.local("2020-04-21 05:00")
    assert list(
        f.adjust_eps(
            rows, [("2020-06-01", 2), ("2022-01-01", 3)], f.local("2021-01-01")
        ).eps_diluted
    ) == [3, 7]


def test_report_release_time_and_revision():
    reports = [
        dict(
            date="2021-03-31", type="EPS", value=1, published_at="2021-04-09T04:00:00Z"
        ),
        dict(date="2021-03-31", type="EPS", value=2, published_at="2021-04-15"),
    ]
    rows = f.taiwan("X", "FinancialStatements", reports, {})
    assert rows.available_at.tolist() == [
        f.local("2021-04-09 12:00"),
        f.local("2021-04-15 23:59:59"),
    ]
    assert rows.EPS.tolist() == [1, 2]


def test_dividend_notice_available_at_announcement():
    notice = dict(
        date="2026-12-16",
        CashExDividendTradingDate="2026-12-10",
        StockExDividendTradingDate="",
        AnnouncementDate="2026-11-25",
        AnnouncementTime="17:13:12",
    )
    row = f.taiwan("2330.TW", "Dividend", [notice], {}).iloc[0]
    assert row.period == pd.Timestamp("2026-12-10")
    assert row.available_at == f.local("2026-11-25 17:13:12")
    assert f.taiwan("2330.TW", "Dividend", [dict(notice, AnnouncementDate="")], {}).empty
