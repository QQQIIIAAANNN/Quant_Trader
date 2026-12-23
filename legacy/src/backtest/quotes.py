"""按需查詢單一標的行情。只用標準函式庫，與歷史交易資料隔離。"""
import json
import math
import os
import time
from collections import OrderedDict
from datetime import datetime, timezone
from http.client import HTTPException
from threading import Lock
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener


if __package__:
    from .intraday import NEW_YORK, session
else:
    from intraday import NEW_YORK, session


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


def completed(rows, cutoff):
    # 來源偶爾另附一筆秒級最後成交，不能當成下一根分 K。
    valid = {t: (p, positive(v)) for t, p, v in rows
             if t % 60 == 0 and t + 60 <= cutoff and positive(p)}
    return [(t, *valid[t]) for t in sorted(valid)]


def yahoo(ticker):
    tw = ticker.endswith((".TW", ".TWO"))
    url = "https://query1.finance.yahoo.com/v8/finance/chart/" + quote(ticker, safe="")
    chart = download(url + "?range=1d&interval=1m&includePrePost=" + ("false" if tw else "true"))["chart"]["result"][0]
    meta = chart["meta"]
    if meta["symbol"].upper() != ticker:
        raise ValueError("報價代號不符")
    data = chart["indicators"]["quote"][0]
    stamp = meta["regularMarketTime"]
    periods = {name: (info["start"], info["end"])
               for name, info in meta.get("currentTradingPeriod", {}).items()
               if name in ("pre", "regular", "post") and info["start"] < info["end"]}
    start, end = periods.get("regular", (None, None))
    now = int(time.time())
    if stamp > now + 60:
        raise ValueError("成交時間在未來")
    volumes = data.get("volume") or []
    rows = [(t, p, volumes[i] if i < len(volumes) else None)
            for i, (t, p) in enumerate(zip(chart.get("timestamp") or [], data.get("close") or []))
            if positive(p) and t <= (min(stamp, now) if tw else now)]
    bars = completed(rows, now)
    result = dict(time=stamp, price=meta["regularMarketPrice"], previous=meta.get("previousClose"),
                  high=meta.get("regularMarketDayHigh"), low=meta.get("regularMarketDayLow"),
                  volume=meta.get("regularMarketVolume"), series=[[t, p] for t, p, _ in rows],
                  start=start, end=end, periods=periods, bars=bars, currency=meta["currency"])
    if end and start <= stamp <= end + 300 and now >= end and stamp >= end:
        result["close_review"] = dict(time=stamp, price=meta["regularMarketPrice"])
    if not tw and bars and bars[-1][0] > stamp and session(bars[-1][0], False, periods)[1] in ("pre", "post", "night"):
        result.update(time=bars[-1][0], price=bars[-1][1], minute=True, previous=None,
                      high=None, low=None, volume=None)
    return result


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


def alpaca_bars(ticker, feed):
    symbol = ticker.replace("-", ".")
    now = int(time.time())
    start = datetime.fromtimestamp(now - 86400, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    url = "https://data.alpaca.markets/v2/stocks/" + quote(symbol, safe="")
    row = download(url + f"/bars?timeframe=1Min&start={start}&limit=1500&feed={feed}",
                   {key: os.environ[key.replace("-", "_")] for key in ("APCA-API-KEY-ID", "APCA-API-SECRET-KEY")})
    if row["symbol"] != symbol:
        raise ValueError("報價代號不符")
    bars = completed(((int(datetime.fromisoformat(b["t"]).timestamp()), b["c"], b.get("v"))
                      for b in row["bars"]), now)
    day = session(bars[-1][0])[0]
    bars = [bar for bar in bars if session(bar[0])[0] == day]
    return dict(price=bars[-1][1], time=bars[-1][0], minute=True, bars=bars,
                series=[[t, p] for t, p, _ in bars], currency="USD")


SOURCES = {"yahoo": yahoo, "fugle": fugle, "alpaca": alpaca,
           "sip": lambda ticker: alpaca_bars(ticker, "sip"),
           "boats": lambda ticker: alpaca_bars(ticker, "boats")}


def provider(ticker):
    tw = ticker.endswith((".TW", ".TWO"))
    source = os.getenv("QUANT_TW_FEED" if tw else "QUANT_US_FEED", "yahoo").lower()
    if source not in (("yahoo", "fugle") if tw else ("yahoo", "alpaca", "sip")):
        raise ValueError("無此報價來源")
    if not tw and os.getenv("QUANT_US_NIGHT_FEED", "").lower() == "boats":
        now = time.time()
        if session(now)[1] == "night" and (source != "sip" or datetime.fromtimestamp(now, NEW_YORK).hour == 20):
            return "boats"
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
        interval = 10 if source in ("alpaca", "fugle") else 30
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
