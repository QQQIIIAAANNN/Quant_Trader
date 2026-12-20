import json
import pandas as pd
from quant_trader.data import events
from quant_trader.llm.client import Client
from quant_trader.llm.extract import extract
from research.events.forward import codes, monthly, observations


def test_codes():
    rows = pd.DataFrame(
        [
            dict(
                symbol="X",
                source="SEC",
                event_id="a",
                published_at="2011-01-01",
                fields='{"items":"2.02,9.01,2.02"}',
            ),
            dict(
                symbol="Y",
                source="上市重訊",
                event_id="b",
                published_at="2011-01-01",
                fields='{"符合條款":"第51款"}',
            ),
        ]
    )
    signals = list(codes(rows))
    assert len(signals) == 9
    assert {x["rule"] for x in signals} == {"E4_2.02", "E4_9.01", "E4_51"}


def test_versions_and_cutoff(tmp_path, monkeypatch):
    monkeypatch.setattr(events, "DB", tmp_path / "shadow.db")
    db = events.connect()

    def fake(body):
        return json.dumps(
            dict(
                type="policy",
                symbols=["X"],
                direction="up",
                guidance="unknown",
                numbers=[],
                confidence=0.8,
            )
        )

    for v in ("1", "2"):
        client = Client(
            dict(
                model="test",
                version=v,
                quantization="q",
                cutoff="2020-01-01",
                max_concurrency=1,
            ),
            fake,
        )
        for d in ["2019-05-01", "2020-01-02"]:
            key = events.save(db, "US", "X", "news", d + "T18:00Z", "RSS", d, {})
            extract(client, key, "text")
    raw = pd.read_sql_query("select * from raw join links using(event_id)", db)
    items = list(observations(db, raw))
    assert len(items) == 2 and all(x["mode"] == "replay" for x in items)
    prices = {
        "US": {
            "X": pd.DataFrame(
                dict(open=100, close=110),
                index=pd.bdate_range("2020-01-01", periods=30),
            )
        }
    }
    assert monthly(items, prices, events.local("2020-01-10")).empty
    result = monthly(items, prices, events.local("2021-01-01"))
    assert (
        len(result) == 2
        and result["count"].sum() == 2
        and not result.sample_ready.any()
    )


def test_replay_isolated(tmp_path, monkeypatch):
    from quant_trader.llm import review

    monkeypatch.setattr(events, "DB", tmp_path / "shadow.db")
    monkeypatch.setattr(review, "resolve_path", lambda n: tmp_path / n)
    db = events.connect()
    events.save(
        db,
        "TW",
        "X",
        "conference",
        "2025-02-01",
        "上市重訊",
        "key",
        {"title": "重大事件"},
    )

    def fake(body):
        assert "重大事件" in body["messages"][1]["content"]
        return json.dumps(
            dict(verdict="veto", reason_code="invalidated", confidence=0.9)
        )

    client = Client(
        dict(
            model="test",
            version="v",
            quantization="q",
            cutoff="2024-01-01",
            max_concurrency=1,
        ),
        fake,
    )
    items = pd.DataFrame(
        [dict(symbol="X", sleeve="V", thesis="a", invalidation="b", horizon_days=20)]
    )
    output = review.daily(
        "TW", "2025-02-02", items, pd.DataFrame(), client, replay=True
    )
    assert output.verdict.tolist() == ["veto"]
    assert not (tmp_path / "data/review").exists()
    raw = pd.read_sql_query("select * from raw join links using(event_id)", db)
    assert next(observations(db, raw))["mode"] == "replay"
