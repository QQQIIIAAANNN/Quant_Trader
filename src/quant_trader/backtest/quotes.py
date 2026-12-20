"""按需查詢單一標的行情。只用標準函式庫，與歷史交易資料隔離。"""
import json
import math
import os
import time
from collections import OrderedDict
from datetime import datetime
from http.client import HTTPException
from threading import Lock
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def download(url, headers=None):
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 (QuantTrader; market research)", **(headers or {})})
    with build_opener(NoRedirect).open(request, timeout=8) as response:
        return json.loads(response.read(2_000_000))


def positive(x):
    if isinstance(x, (float, int)) and math.isfinite(x) and x > 0:
        return x
    return None


def yahoo(ticker):
    url = "https://query1.finance.yahoo.com/v8/finance/chart/" + quote(ticker, safe="")
    chart = download(url + "?range=1d&interval=1m&includePrePost=false")["chart"]["result"][0]
    meta = chart["meta"]
    if meta["symbol"].upper() != ticker:
        raise ValueError("報價代號不符")
    closes = chart["indicators"]["quote"][0].get("close") or []
    stamp = meta["regularMarketTime"]
    points = [[t, p] for t, p in zip(chart.get("timestamp") or [], closes) if positive(p) and t <= stamp]
    session = meta.get("currentTradingPeriod", {}).get("regular", {})
    return dict(time=stamp, price=meta["regularMarketPrice"], previous=meta.get("previousClose"),
                high=meta.get("regularMarketDayHigh"), low=meta.get("regularMarketDayLow"),
                volume=meta.get("regularMarketVolume"), series=points,
                start=session.get("start"), end=session.get("end"), currency=meta["currency"])


def fugle(ticker):
    code = ticker.split(".")[0]
    row = download("https://api.fugle.tw/marketdata/v1.0/stock/intraday/quote/" + quote(code, safe=""),
                   {"X-API-KEY": os.environ["FUGLE_API_KEY"]})
    if row["symbol"] != code:
        raise ValueError("報價代號不符")
    trade = row["lastTrade"]
    return dict(price=trade["price"], time=int(trade["time"]) // 1_000_000,
                previous=row.get("previousClosePrice"), high=row.get("highPrice"), low=row.get("lowPrice"),
                volume=None, series=[], currency="TWD")


def alpaca(ticker):
    symbol = ticker.replace("-", ".")
    row = download("https://data.alpaca.markets/v2/stocks/" + quote(symbol, safe="") + "/snapshot?feed=iex",
                   {key: os.environ[key.replace("-", "_")] for key in ("APCA-API-KEY-ID", "APCA-API-SECRET-KEY")})
    trade = row["latestTrade"]
    stamp = datetime.fromisoformat(trade["t"].replace("Z", "+00:00"))
    return dict(price=trade["p"], time=int(stamp.timestamp()), previous=None, high=None, low=None,
                volume=None, series=[], currency="USD")


SOURCES = {"yahoo": yahoo, "fugle": fugle, "alpaca": alpaca}


def provider(ticker):
    tw = ticker.endswith((".TW", ".TWO"))
    source = os.getenv("QUANT_TW_FEED" if tw else "QUANT_US_FEED", "yahoo").lower()
    if source not in ("yahoo", "fugle" if tw else "alpaca"):
        raise ValueError("無此報價來源")
    return source


class QuoteFeed:
    """合併同一標的的重複查詢。失敗時只保留同來源、同標的的舊值。"""

    def __init__(self):
        self.lock = Lock()
        self.cache = OrderedDict()
        self.inflight = set()

    def get(self, ticker):
        source = provider(ticker)
        key = source, ticker
        interval = 30 if source == "yahoo" else 10
        with self.lock:
            expires, old = self.cache.get(key, (0, None))
            if expires > time.monotonic() or key in self.inflight or len(self.inflight) >= 4:
                return old
            self.inflight.add(key)
        result = None
        try:
            result = SOURCES[source](ticker)
            now = int(time.time())
            if (not positive(result["price"]) or not positive(result["time"]) or result["time"] > now + 60
                    or old and result["time"] < old["time"]):
                raise ValueError("報價無效或時間倒退")
            for k in ("previous", "high", "low", "volume"):
                result[k] = positive(result.get(k))
            result.update(source=source, ticker=ticker, fetched=now, interval=interval, failed=False)
            json.dumps(result, allow_nan=False)
        except (HTTPException, OSError, KeyError, ValueError, TypeError, IndexError, AttributeError, OverflowError):
            result = dict(old, failed=True) if old else None
        finally:
            with self.lock:
                self.inflight.discard(key)
                self.cache[key] = time.monotonic() + interval, result
                if len(self.cache) > 128:
                    self.cache.popitem(last=False)
        return result
