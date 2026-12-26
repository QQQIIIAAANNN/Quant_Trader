from types import SimpleNamespace

import pandas as pd
import pytest

from quant_trader.data import reports
from quant_trader.forecast.features import reactions


def rows(*events):
    return pd.DataFrame(events, columns=["startdatetime", "eventtype", "epssurprisepct"])


def test_only_published_and_upcoming_reports_are_kept():
    now = pd.Timestamp("2026-12-26", tz="UTC")
    table = reports.tidy(
        rows(
            ("2027-01-28T21:00:00.000Z", "EAD", None),
            ("2026-12-25T21:00:00.000Z", "EAD", 0.0),  # 昨晚該公布，來源還沒補上結果
            ("2026-11-02T21:30:00.000Z", "ERA", 5.8),
            ("2026-08-08T20:00:00.000Z", "EAD", 0.0),  # 很久以前排定，一直沒有結果
        ), now,
    )  # fmt: skip
    assert table.time.dt.strftime("%Y-%m-%d").tolist() == ["2026-11-02", "2026-12-25", "2027-01-28"]
    assert table.surprise.iloc[0] == 5.8


def test_companies_without_reports_have_an_empty_table(tmp_path, monkeypatch):
    monkeypatch.setattr(reports, "CACHE", tmp_path)
    empty = [reports.reports_for("SPY"), reports.tidy(rows(), pd.Timestamp("2026-12-26", tz="UTC"))]
    assert all(reactions(table, pd.bdate_range("2024-01-01", periods=9), "US").empty for table in empty)


def test_refused_requests_can_be_retried(monkeypatch):
    reply = SimpleNamespace(status_code=401)
    monkeypatch.setattr(reports.yf, "Ticker", lambda _: SimpleNamespace(_data=SimpleNamespace(post=lambda *_, **__: reply)))
    with pytest.raises(reports.YFRateLimitError):
        reports.fetch_reports("AAPL")
