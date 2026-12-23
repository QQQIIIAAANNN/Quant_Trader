"""盤中資料模擬正常、延遲與失效情形，測試不連外。"""
from http.client import IncompleteRead

import pytest

from quant_trader.backtest import quotes


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for key in ("QUANT_TW_FEED", "QUANT_US_FEED", "FUGLE_API_KEY", "APCA_API_KEY_ID", "APCA_API_SECRET_KEY"):
        monkeypatch.delenv(key, raising=False)


def test_yahoo_minute_series_excludes_gaps_and_later_prices(monkeypatch):
    meta = dict(symbol="6590.TWO", regularMarketPrice=22, regularMarketTime=90, previousClose=20,
                currency="TWD", currentTradingPeriod={"regular": {"start": 1, "end": 120}})
    chart = dict(meta=meta, timestamp=[10, 40, 70, 100],
                 indicators={"quote": [{"close": [20, None, 21, 999]}]})
    monkeypatch.setattr(quotes, "download", lambda url: {"chart": {"result": [chart]}})
    q = quotes.QuoteFeed().get("6590.TWO")
    assert q["series"] == [[10, 20], [70, 21]]
    assert q["previous"] == 20 and q["price"] == 22 and q["end"] == 120
    assert q["source"] == "yahoo" and not q["failed"]
    assert quotes.QuoteFeed().get("2330.TW") is None


def test_keys_are_only_sent_to_selected_provider(monkeypatch):
    monkeypatch.setenv("QUANT_TW_FEED", "fugle")
    monkeypatch.setenv("QUANT_US_FEED", "alpaca")
    feed = quotes.QuoteFeed()
    assert feed.get("2330.TW") is None
    for key in ("FUGLE_API_KEY", "APCA_API_KEY_ID", "APCA_API_SECRET_KEY"):
        monkeypatch.setenv(key, "secret_test_value")

    def fake(url, headers):
        if "fugle" in url:
            assert url.endswith("/2330") and headers == {"X-API-KEY": "secret_test_value"}
            return dict(symbol="2330", lastTrade=dict(time=1704067200000000, price=222))
        assert url.endswith("/BRK.B/snapshot?feed=iex")
        assert set(headers) == {"APCA-API-KEY-ID", "APCA-API-SECRET-KEY"}
        return {"latestTrade": {"t": "2024-01-01T00:00:00.123456789Z", "p": 430.2}}

    monkeypatch.setattr(quotes, "download", fake)
    for ticker, source in (("2330.TW", "fugle"), ("BRK-B", "alpaca")):
        q = quotes.QuoteFeed().get(ticker)
        assert q["time"] == 1704067200 and q["source"] == source and q["interval"] == 10
        assert "secret_test_value" not in str(q)


def test_cache_failure_and_recovery(monkeypatch):
    clock = [1]
    monkeypatch.setattr(quotes.time, "monotonic", lambda: clock[0])
    replies = iter([123, IncompleteRead(b""), 122, 124])
    def fake(ticker):
        stamp = next(replies)
        if isinstance(stamp, Exception):
            raise stamp
        return dict(price=100, time=stamp)
    monkeypatch.setitem(quotes.SOURCES, "yahoo", fake)
    feed = quotes.QuoteFeed()
    first = feed.get("NVDA")
    assert feed.get("NVDA") == first
    for now in [32, 68]:
        clock[0] = now
        assert feed.get("NVDA") == dict(first, failed=True)
    clock[0] = 100
    assert feed.get("NVDA")["time"] == 124
    assert not feed.get("NVDA")["failed"]


@pytest.mark.parametrize("price", [0, -1, None, float("inf"), float("nan")])
def test_no_bad_price_or_historical_fallback(monkeypatch, price):
    monkeypatch.setitem(quotes.SOURCES, "yahoo", lambda t: dict(price=price, time=100))
    assert quotes.QuoteFeed().get("SPY") is None
