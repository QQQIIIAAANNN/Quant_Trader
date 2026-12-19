import pandas as pd
import pytest

from quant_trader.models import Market
from quant_trader.monitor.language import apply_review, screen
from research.broad.events import study, summary, timestamp

STAMP = pd.Timestamp("2026-03-06T14:30Z")
ANSWERS = dict(industry="半導體", importance="高", direction=1, ttl_sessions=1)


def event():
    item = dict(title="晶片訂單", source="中央社", status="報導", published="2026-03-06T14:29Z", seen=STAMP.isoformat())
    apply_review(item, ANSWERS, STAMP)
    return item


def test_review_validation_and_idempotence():
    row = event()
    screen([row, dict(row, review_version=0, status="待核實")], "/missing")
    assert row["review"] == "優先閱讀" and row["reviewed"] == STAMP.isoformat()
    with pytest.raises(ValueError):
        apply_review(row, dict(ANSWERS, ttl_sessions=0), STAMP)
    row["source"] = "SEC"
    apply_review(row, ANSWERS, STAMP)
    assert row["industry"] == "未分類" and row["model_answers"]["industry"] == "半導體"
    with pytest.raises(ValueError):
        timestamp("2026-03-06")


def test_expiry_and_late_review_does_not_backdate():
    pytest.importorskip("exchange_calendars")
    dates = pd.bdate_range("2026-03-05", periods=8)
    panel = pd.concat([pd.DataFrame(dict(symbol=s, date=dates, open=100., close=p, sector=k))
                       for s, p, k in [("X", 110., "Information Technology"), ("Y", 90., "Utilities")]])
    now = pd.Timestamp("2026-03-16T22:00Z")
    row = event()
    result = study([row, dict(row, status="待核實")], panel, Market.US, now)
    assert result.status.tolist() == ["settled", "expired"]
    assert result.entry.dt.day.tolist() == [6, 9]
    assert result.actual.iloc[0] == pytest.approx(.1)
    assert result.excess.iloc[0] == pytest.approx(.1)
    assert summary(pd.concat([result, result])).n.item() == 1
    row.update(ttl_sessions=5, evidence_seen="2026-03-09T13:30Z")
    later = study([row], panel, Market.US, pd.Timestamp("2026-03-10T21:00Z"))
    assert later.status.tolist() == ["pending", "pending"]
    assert later.entry.iloc[1].day == 10  # 美東夏令時間
    assert later.expiry.iloc[1].day == 12
    missing = study([row], panel[panel.date.dt.day != 12], Market.US, now)
    assert missing.status.eq("missing").all()


def test_event_ignores_unavailable_assessment_and_unverified_price_discontinuity():
    pytest.importorskip("exchange_calendars")
    dates = pd.bdate_range("2026-03-05", periods=8)
    panel = pd.DataFrame(dict(symbol="X", date=dates, open=5., close=10.,
                              sector="Information Technology", segment=[0]+[1]*7))
    item = event()
    assert study([item], panel, Market.US, STAMP - pd.Timedelta(seconds=10)).empty
    result = study([item], panel, Market.US, pd.Timestamp("2026-03-18T20:00Z"))
    assert result.status.tolist() == ["missing", "expired"] and summary(result).empty
