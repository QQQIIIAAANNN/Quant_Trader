import sqlite3
from contextlib import closing
from datetime import datetime

import pytest

from quant_trader.backtest import intraday, quotes, watch


def epoch(iso):
    return int(datetime.fromisoformat(iso).timestamp())


@pytest.mark.parametrize("iso,day,phase", [
    ("2026-12-14T01:30Z", "2026-12-14", "night"),
    ("2026-12-14T06:30Z", "2026-12-14", "night"),
    ("2026-12-12T02:30Z", "2026-12-12", "closed"),
    ("2026-12-14T14:29Z", "2026-12-14", "pre"),
    ("2026-07-13T13:30Z", "2026-07-13", "regular"),
    ("2026-07-13T20:00Z", "2026-07-13", "post"),
])
def test_dst_and_overnight(iso, day, phase):
    assert intraday.session(epoch(iso)) == (day, phase)


def quote(start="2026-07-13T14:00Z", price=96):
    bars = [(epoch(start) + i*60, 100 if i < 15 else price, 10 if i < 13 else 30) for i in range(18)]
    now = bars[-1][0] + 60
    return dict(ticker="SPY", bars=bars, source="yahoo", time=now, fetched=now, failed=False, price=price)


def test_dropout_single_bad_tick_and_incomplete_minutes():
    q = quote()
    now = q["time"]
    view = intraday.observation(q, now)
    assert view["status"] == "recent" and view["latest"]["side"] == "down"
    assert view["latest"]["ratio"] == 3
    assert not intraday.observation(q, now-1)["events"]
    q["bars"][1] = (q["bars"][1][0], 30, 10)
    assert intraday.observation(q, now)["latest"]["base"] == 100
    q["bars"][-1] = (now-60, 100, None)
    view = intraday.observation(q, now)
    assert not view["events"] and view["latest"]["ratio"] is None
    q["bars"].pop(5)
    assert intraday.observation(q, now)["status"] == "short"


def test_market_boundaries_and_close_review():
    q = quote("2026-07-13T13:20Z")
    assert not intraday.observation(q, q["time"])["events"]
    q = quote("2026-07-13T16:45Z")
    end = epoch("2026-07-13T17:00Z")
    q.update(periods=dict(regular=(end-12600, end), post=(end, end+14400)))
    assert intraday.observation(q, q["time"])["status"] == "short"
    q = quote()
    q.update(periods=dict(regular=(end-12600, end)), close_review=dict(time=end, price=99))
    assert "held" not in intraday.observation(q, q["time"])["events"][0]
    assert not intraday.observation(dict(q, fetched=end), end)["events"][0]["held"]
    q = quote("2026-12-14T04:50Z", 104)
    assert not intraday.observation(q, q["time"])["events"]


def test_record_does_not_backfill_or_realert():
    q = quote()
    now = q["time"]
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(watch.SCHEMA)
        assert watch.record(db, "SPY", q, now)[1] == "down"
        assert watch.record(db, "SPY", q, now + 60)[1] is None
        assert watch.record(db, "SPY", dict(q, failed=True), now + 70) == ("offline", None)
        assert watch.record(db, "SPY", dict(q, fetched=now+120), now+120) == ("delayed", None)
        assert db.execute("SELECT sum(alert),count(side) FROM observations").fetchone() == (1, 2)


def test_overnight_opt_in_and_active_bar_excluded(monkeypatch):
    monkeypatch.setenv("QUANT_US_FEED", "sip")
    monkeypatch.setenv("QUANT_US_NIGHT_FEED", "boats")
    monkeypatch.setenv("APCA_API_KEY_ID", "test")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test")
    monkeypatch.setattr(quotes.time, "time", lambda: epoch("2026-12-14T01:10Z"))
    assert quotes.provider("SPY") == "boats"
    monkeypatch.setattr(quotes.time, "time", lambda: epoch("2026-12-14T02:10Z"))
    assert quotes.provider("SPY") == "sip"

    def load(url, headers):
        assert url.endswith("feed=sip")
        return dict(symbol="SPY", bars=[dict(t="2026-12-14T02:09:00Z", c=10, v=30),
                                       dict(t="2026-12-14T02:10:00Z", c=30, v=0)])

    monkeypatch.setattr(quotes, "download", load)
    q = quotes.QuoteFeed().get("SPY")
    assert q["price"] == 10 and len(q["bars"]) == 1
