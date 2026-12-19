"""基本面快照只讀當時已公布的離線資料。"""
import json

import pandas as pd
import pytest

from research.trend import fundamentals as fund


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    monkeypatch.setattr(fund, "ROOT", tmp_path)
    monkeypatch.setattr(fund, "END", "2025-06-30")


def test_tw_uses_prior_observation_and_prior_positive_pe_history(tmp_path):
    days = pd.bdate_range("2024-01-01", periods=255)
    frame = pd.DataFrame(dict(date=days, PER=[*range(1, 253), 300, 20, 1000], PBR=1.1))
    frame.to_parquet(tmp_path / "2330.TW_TaiwanStockPER.parquet", index=False)
    before, failed, passed = [fund.snapshot("2330.TW", d) for d in days[-3:]]
    assert before["cutoff"] is before["passed"] is None
    assert failed["available"] == str(days[252].date())
    assert failed["pe"] == 300 and failed["cutoff"] == pytest.approx(201.8)
    assert failed["passed"] is False
    assert passed["pe"] == 20 and passed["pbr"] == 1.1 and passed["passed"] is True
    assert fund.quality("2330.TW", days[-3:]).tolist() == [False, False, True]
    assert fund.snapshot("2330.TW", days[-1] + pd.Timedelta(days=8)) is None
    json.dumps([before, failed, passed], allow_nan=False)


def test_us_filing_dates_corrections_and_cap(tmp_path):
    reports = pd.DataFrame({
        "filed": ["2025-02-12", "2025-05-05", "2025-06-01", "2025-06-30"],
        "end": ["2024-12-31", "2025-03-31", "2024-12-31", "2025-03-31"],
        "liability_ratio": [.8, .7, .9, .9],
        "liabilities_estimated": [False, True, False, False],
        "net_income_quarter": [None, 42., None, -3.],
        "net_income_year": [5., None, -1., None],
    })
    reports.to_parquet(tmp_path / "NVDA_sec.parquet", index=False)
    same_day = fund.snapshot("NVDA", pd.Timestamp("2025-05-05 17:00"))
    assert same_day["period"] == "year" and same_day["net_income"] == 5
    assert same_day["passed"] is False and same_day["estimated"] is False
    result = fund.snapshot("NVDA", pd.Timestamp("2025-09-01"))
    assert result == dict(as_of="2025-06-30", available="2025-05-05", passed=True,
                          liability_ratio=.7, estimated=True, net_income=42.,
                          period="quarter", end="2025-03-31")
    assert fund.quality("NVDA", pd.to_datetime(["2025-05-05", "2025-06-30"])).tolist() == [False, True]
    json.dumps(result, allow_nan=False)


def test_missing_expired_and_non_finite(tmp_path):
    day = pd.Timestamp("2025-06-30")
    assert fund.snapshot("SPY", day) is None
    path = tmp_path / "NVDA_sec.parquet"
    pd.DataFrame().to_parquet(path, index=False)
    assert fund.snapshot("NVDA", day) is None
    report = pd.DataFrame([dict(filed="2025-01-10", end="2024-12-31", liability_ratio=.7,
                                liabilities_estimated=True, net_income_quarter=float("nan"),
                                net_income_year=float("inf"))])
    report.to_parquet(path, index=False)
    assert fund.snapshot("NVDA", day) is None
    assert fund.snapshot("NVDA", pd.Timestamp("2025-01-10")) is None
    view = fund.snapshot("NVDA", pd.Timestamp("2025-01-11"))
    assert view["net_income"] is view["passed"] is None
    json.dumps(view, allow_nan=False)
