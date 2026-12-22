import json

import pandas as pd

from quant_trader.data import events


def test_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(events, "DB", tmp_path / "test.db")
    db = events.connect()
    stamp = "2026-01-01T20:00:00Z"
    events.save(db, "US", "A", "news", stamp, "RSS", "url", {"title": "first"})
    end = pd.Timestamp.now(events.TAIPEI)
    events.save(db, "US", "A", "news", stamp, "RSS", "url", {"title": "overwrite"})
    events.save(db, "US", "B", "news", stamp, "RSS", "url", {"title": "duplicate"})
    frame = events.load("US", "2026-01-01", end)
    assert len(frame) == 1 and frame.iloc[0].published_at == pd.Timestamp(
        "2026-01-02T04:00:00+08:00"
    )
    assert json.loads(frame.iloc[0].fields)["title"] == "first"
    assert frame.iloc[0].symbol == "A"
    assert events.load(
        "US", "2026-01-01", pd.Timestamp.now(events.TAIPEI)
    ).symbol.tolist() == ["A", "B"]
    assert events.load("US", "2026-01-01", end.normalize()).empty


def test_sources(monkeypatch):
    monkeypatch.setattr(
        events,
        "get_json",
        lambda _: [
            {
                "公司代號": "2330",
                "主旨 ": "法說會",
                "發言日期": "1150112",
                "發言時間": "90230",
            }
        ],
    )
    assert next(events.disclosures("上市重訊"))[2] == "conference"
    recent = dict(
        form=["8-K"],
        acceptanceDateTime=[pd.Timestamp.now("UTC").isoformat()],
        accessionNumber=["1-2"],
        primaryDocument=["a.htm"],
        items=["2.02"],
        primaryDocDescription=["results"],
    )
    monkeypatch.setattr(events, "get_json", lambda _: {"filings": {"recent": recent}})
    assert next(events.filings("ABC", 1))[-1]["items"] == "2.02"


def test_backfill(tmp_path, monkeypatch):
    monkeypatch.setattr(events, "DB", tmp_path / "test.db")
    db = events.connect()
    stamp = pd.Timestamp.now("UTC") - pd.Timedelta(days=1)

    def page(t, acc):
        return dict(
            form=["8-K"],
            acceptanceDateTime=[t.isoformat()],
            accessionNumber=[acc],
            primaryDocument=["x"],
            items=["1.01"],
            primaryDocDescription=["test"],
        )

    history = {
        "filings": dict(
            recent=page(stamp, "new"),
            files=[dict(name="old.json", filingTo="2010-01-02")],
        )
    }
    monkeypatch.setattr(
        events,
        "get_json",
        lambda url: (
            page(pd.Timestamp("2010-01-01T20:00Z"), "old")
            if url.endswith("old.json")
            else history
        ),
    )
    for start in ["2007-01-01", None]:
        for row in events.filings("ABC", 1, start):
            events.save(db, *row)
    assert db.execute("select count(*) from raw").fetchone()[0] == 2
    assert events.load("US", "2007", "2011").empty
