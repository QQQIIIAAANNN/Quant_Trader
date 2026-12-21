import json

import pandas as pd
import pytest

from quant_trader.data import events
from quant_trader.llm import review
from quant_trader.llm.client import Client
from quant_trader.llm.extract import extract

CFG = dict(
    model="fake", version="a", quantization="Q4", cutoff="2024-01-01", max_concurrency=1
)
KEY = dict(date="2025-01-01", symbol="X", sleeve="M", market="US")


@pytest.fixture(autouse=True)
def scratch(monkeypatch, tmp_path):
    monkeypatch.setattr(events, "DB", tmp_path / "test.db")
    monkeypatch.setattr(review, "resolve_path", lambda name: tmp_path / name)


@pytest.mark.parametrize(
    "reply,n",
    [
        ("bad", 2),
        ("{}", 2),
        ('{"verdict":"veto","reason_code":"intact","confidence":1}', 2),
        (TimeoutError, 1),
    ],
)
def test_fail_open(reply, n):
    calls = []

    def fake(body):
        calls.append(body)
        if reply is TimeoutError:
            raise TimeoutError()
        return reply

    client = Client(CFG, fake)
    for _ in range(2):
        assert review.judge(client, KEY, {})["verdict"] == "keep"
    assert len(calls) == n


def test_cutoff_and_retry():
    calls = []

    def fake(body):
        assert body["temperature"] == 0 and "tools" not in body
        calls.append(body)
        return (
            "bad"
            if len(calls) == 1
            else json.dumps(
                dict(verdict="reduce", reason_code="adverse", confidence=0.7)
            )
        )

    client = Client(CFG, fake)
    assert review.judge(client, dict(KEY, date="2024-01-01"), {})["verdict"] == "keep"
    row = pd.DataFrame(
        [dict(KEY, thesis="test", invalidation="reversal", horizon_days=5)]
    )
    for _ in range(2):
        result = review.daily("US", "2025-01-01T22:00Z", row, row, client)
        assert (
            result.columns.tolist() == review.COLUMNS
            and result.verdict.tolist() == ["reduce"]
        )
    assert len(calls) == 2


def test_facts():
    calls = []

    def fake(body):
        calls.append(body)
        return json.dumps(
            dict(
                type="earnings",
                symbols=["X"],
                direction="up",
                guidance="unknown",
                numbers=["123"],
                confidence=0.8,
            )
        )

    client = Client(CFG, fake)
    assert extract(client, "bad", "profit 456") is None
    for _ in range(2):
        assert extract(client, "ok", "profit 123")["quantization"] == "Q4"
    assert len(calls) == 3


def test_review_consumer(tmp_path):
    from quant_trader.portfolio import read_reviews

    fake = Client(
        CFG,
        lambda body: '{"verdict":"veto","reason_code":"invalidated","confidence":0.8}',
    )
    rows = pd.DataFrame(
        [dict(KEY, thesis="test", invalidation="reversal", horizon_days=5)]
    )
    review.daily("US", "2025-01-01T22:00Z", rows, pd.DataFrame(), fake)
    days = pd.DatetimeIndex(["2025-01-01"])
    assert read_reviews("US", days, CFG["cutoff"], tmp_path / "data/review")[
        days[0]
    ] == {"M/X": "veto"}


def test_readonly_snapshot(tmp_path):
    path = tmp_path / "portfolio.json"
    raw = json.dumps(
        dict(
            history=[dict(day="2025-01-01")],
            positions={
                "M/X": dict(
                    symbol="X",
                    sleeve="M",
                    reason="trend",
                    invalidation="stop",
                    horizon_days=20,
                )
            },
        )
    )
    path.write_text(raw)
    fake = Client(
        CFG, lambda body: '{"verdict":"keep","reason_code":"intact","confidence":0.8}'
    )
    result = review.review_files("US", "2025-01-01T22:00Z", path, fake)
    assert result.symbol.tolist() == ["X"] and path.read_text() == raw
    assert "trend" in (tmp_path / "reports/events/US_2025-01-01.md").read_text()
    with pytest.raises(ValueError):
        review.review_files("US", "2024-12-31T22:00Z", path, fake)


def test_incremental_extraction_and_number_boundary():
    from quant_trader.llm.extract import VERSION, pending

    client = Client(
        CFG,
        lambda body: json.dumps(
            dict(
                type="policy",
                symbols=["X"],
                direction="unknown",
                guidance="unknown",
                numbers=["12"],
                confidence=0.9,
            )
        ),
    )
    db = events.connect()
    events.save(db, "TW", "X", "news", "2023-01-01", "RSS", "old", {"title": "120"})
    key = events.save(db, "TW", "X", "news", "2024-02-01", "RSS", "x", {"title": "120"})
    assert extract(client, key, "120") is None
    meta = client.metadata(VERSION)
    assert [k for k, _ in pending(db, meta)] == [key]
    db.execute("INSERT INTO facts VALUES(?,?,?)", (key, "2023-01-02", json.dumps(meta)))
    assert not pending(db, meta)
    assert len(pending(db, dict(meta, version="new"))) == 1
