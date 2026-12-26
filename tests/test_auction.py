import json
from datetime import datetime, timedelta

import pytest

from quant_trader.data import auction


def tw(h, m, s=0):
    return datetime(2026, 12, 28, h, m, s, tzinfo=auction.ZONE)


def test_unverified_values_are_not_prices():
    names = auction.channels(["2330.TW", "8299.TWO"])
    assert list(names) == ["tse_2330.tw", "otc_8299.tw"]
    row = dict(ex="tse", ch="2330.tw", d="20261228", t="08:47:00", z="150", pz="-")
    result = auction.observations(names, [row], tw(8, 48))
    assert result["8299.TWO"] == {"status": "missing"}
    assert result["2330.TW"] == dict(status="preopen_time", raw=row)
    for stale in [{"d": "20261224"}, {"t": "08:29:59"}, {"t": "08:49:00"}, {"t": "09:00:00"}]:
        result = auction.observations(names, [row | stale], tw(8, 48))
        assert result["2330.TW"]["status"] == "outside_window"
    with pytest.raises(ValueError):
        auction.channels(["AAPL"])


def test_record_starts_late_and_drops_replies_after_open(monkeypatch, tmp_path):
    now = [tw(8, 59, 4)]

    def delay(n):
        now[0] += timedelta(seconds=n)

    def fetch(names):
        delay(31 if now[0].second == 30 else 1)
        return []

    monkeypatch.setattr(auction, "sleep", delay)
    monkeypatch.setattr(auction, "clock", lambda: now[0])
    monkeypatch.setattr(auction, "fetch", fetch)
    day = now[0].date()
    auction.record(auction.channels(["8299.TWO"]), day, tmp_path)
    log = [json.loads(line) for line in (tmp_path / f"{day}.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(log) == 2
    assert log[0]["requested"] == tw(8, 59, 4).isoformat()
    assert log[1]["requested"] == tw(8, 59, 30).isoformat()
    assert "observations" not in log[1] and "error" in log[1]
    with pytest.raises(ValueError):
        auction.record({}, day, tmp_path)
    with pytest.raises(ValueError):
        auction.record({}, day - timedelta(days=1), tmp_path)


def test_probe_refusal_is_not_market_data(monkeypatch):
    response = auction.requests.Response()
    response.status_code = 200
    response._content = b"<html>access refused</html>"
    monkeypatch.setattr(auction.requests, "get", lambda *a, **k: response)
    with pytest.raises(ValueError, match="JSON"):
        auction.fetch(auction.channels(["2330.TW"]))
