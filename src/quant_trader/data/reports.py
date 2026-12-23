"""美股財報公布時間：SEC 8-K「營運結果」項目的受理時間；下一次公布日取自 Yahoo。"""

import functools
import json
import time
from datetime import date

import pandas as pd
import requests
import yfinance as yf

from quant_trader.data.store import _safe_name
from quant_trader.data.universe import CACHE, END, START

SUBMISSIONS = "https://data.sec.gov/submissions/"
TICKERS = "https://raw.githubusercontent.com/jadchaar/sec-cik-mapper/main/mappings/stocks/ticker_to_cik.json"
AGENT = {"User-Agent": "forecast-research/1.0"}
RESULTS = {"2.02", "12"}  # 2004-08 以前編號是第 12 項
PAUSE = 0.6  # 每次請求後的秒數；SEC 限制每秒 10 次


@functools.cache
def company_ids():
    """股票代號對應的 SEC 公司編號。"""
    path = CACHE / "ticker_to_cik.json"
    if not path.exists():
        path.write_text(requests.get(TICKERS, timeout=60).text, encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def _filings(name):
    r = requests.get(SUBMISSIONS + name, headers=AGENT, timeout=30)
    time.sleep(PAUSE)
    r.raise_for_status()
    return r.json()


def _results(table):
    rows = zip(table["form"], table["items"], table["acceptanceDateTime"])
    return [accepted for form, items, accepted in rows if form == "8-K" and RESULTS & set(items.split(","))]


def fetch_reports(symbol, since=START):
    """since 之後每次公布財報的受理時間（UTC）；不在 SEC 名單或不申報 8-K 的公司回傳空清單。"""
    company = company_ids().get(symbol)
    if company is None:
        return []
    filings = _filings(f"CIK{int(company):010d}.json")["filings"]
    older = [_filings(f["name"]) for f in filings["files"] if f["filingTo"] >= f"{since:%Y-%m-%d}"]
    return sorted(t for table in (filings["recent"], *older) for t in _results(table))


def path_of(symbol):
    return CACHE / "reports" / f"{_safe_name(symbol)}.json"


def reports_for(symbol):
    """只讀快取；沒有資料回傳空清單。"""
    path = path_of(symbol)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def update_reports(symbol):
    """行情快照終日之後還沒更新過才重抓。"""
    path = path_of(symbol)
    if path.exists() and date.fromtimestamp(path.stat().st_mtime) > END:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fetch_reports(symbol)), encoding="utf-8")


def next_report(symbol):
    """Yahoo 公告的下一次財報時間（UTC）；沒有時回傳空清單。"""
    try:
        dates = yf.Ticker(symbol).get_earnings_dates(limit=8)
    except Exception as error:  # Yahoo 頁面偶爾解析失敗；少了財報日仍可預測
        print(f"{symbol} 查不到下一次財報日：{error}")
        return []
    if dates is None:
        return []
    ahead = dates.index[dates.index > pd.Timestamp.now(tz="UTC")]
    return [ahead.min().tz_convert("UTC").isoformat()] if len(ahead) else []
