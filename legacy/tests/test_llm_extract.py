import json

import pytest

from quant_trader.data import events
from quant_trader.llm.client import Client
from quant_trader.llm.extract import extract

CFG = dict(
    model="fake", version="a", quantization="Q4", cutoff="2024-01-01", max_concurrency=1
)


@pytest.fixture(autouse=True)
def scratch(monkeypatch, tmp_path):
    monkeypatch.setattr(events, "DB", tmp_path / "test.db")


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
