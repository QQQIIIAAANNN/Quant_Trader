"""收盤後獨立執行。每份原文只留第一次觀測。"""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pandas as pd
import requests

from quant_trader.config import CONFIG_DIR, load_yaml, resolve_path
from quant_trader.data.news import TAIPEI, fetch_news, news_query
from quant_trader.monitor import roc_date
from quant_trader.monitor.events import API

DB = resolve_path("data/events/archive.sqlite")
COLUMNS = "event_id type symbol published_at first_seen_at source fields".split()


def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB, timeout=30)
    db.executescript("""
    CREATE TABLE IF NOT EXISTS raw(event_id TEXT PRIMARY KEY, type TEXT, published_at TEXT,
        first_seen_at TEXT, source TEXT, fields TEXT);
    CREATE TABLE IF NOT EXISTS links(event_id TEXT, market TEXT, symbol TEXT, PRIMARY KEY(event_id, market, symbol));
    CREATE TABLE IF NOT EXISTS linked_at(event_id TEXT,market TEXT,symbol TEXT,seen TEXT,
        PRIMARY KEY(event_id,market,symbol));
    CREATE VIEW IF NOT EXISTS observed AS
        SELECT event_id,type,symbol,market,published_at,coalesce(seen,first_seen_at) AS first_seen_at,source,fields
        FROM raw JOIN links USING(event_id) LEFT JOIN linked_at USING(event_id,market,symbol);
    CREATE TABLE IF NOT EXISTS facts(event_id TEXT PRIMARY KEY, extracted_at TEXT, payload TEXT);
    """)
    return db


def local(value):
    t = pd.Timestamp(value)
    return t.tz_localize(TAIPEI) if t.tzinfo is None else t.tz_convert(TAIPEI)


def save(db, market, symbol, kind, published, source, identity, fields):
    observed = datetime.now(TAIPEI)
    if not identity or pd.isna(published) or local(published) > observed:
        raise ValueError("無識別碼或發布時間在未來")
    key = hashlib.sha256(identity.encode()).hexdigest()
    with db:
        db.execute(
            "INSERT OR IGNORE INTO raw VALUES(?,?,?,?,?,?)",
            (
                key,
                kind,
                local(published).isoformat(),
                observed.isoformat(),
                source,
                json.dumps(fields, ensure_ascii=False),
            ),
        )
        added = db.execute(
            "INSERT OR IGNORE INTO links VALUES(?,?,?)", (key, market, symbol)
        )
        if added.rowcount:
            db.execute(
                "INSERT INTO linked_at VALUES(?,?,?,?)",
                (key, market, symbol, observed.isoformat()),
            )
    return key


def load(market, start, end):
    """依首次取得時間閉區間查詢，排除當時尚未完成的萃取。"""
    with connect() as db:
        result = pd.read_sql_query(
            """SELECT event_id,type,symbol,published_at,first_seen_at,source,
            CASE WHEN extracted_at <= ? THEN json_set(fields,'$.facts',json(payload)) ELSE fields END fields
            FROM observed LEFT JOIN facts USING(event_id)
            WHERE market=? AND first_seen_at BETWEEN ? AND ? ORDER BY first_seen_at,event_id,symbol""",
            db,
            params=[
                local(end).isoformat(),
                market,
                local(start).isoformat(),
                local(end).isoformat(),
            ],
        )
    for col in ["published_at", "first_seen_at"]:
        result[col] = pd.to_datetime(
            result[col], utc=True, format="mixed"
        ).dt.tz_convert(TAIPEI)
    return result[COLUMNS]


def universe():
    path = CONFIG_DIR / "universe_core.yaml"
    cfg = load_yaml(path if path.exists() else CONFIG_DIR / "indexed.yaml")
    return {m: x["symbols"] for m, x in cfg["markets"].items()}


def get_json(url):
    headers = (
        {"User-Agent": os.getenv("SEC_USER_AGENT", "QuantTrader research")}
        if "sec.gov/" in url
        else {}
    )
    response = requests.get(url, headers=headers, timeout=25)
    response.raise_for_status()
    return response.json()


def ciks():
    return {
        x["ticker"]: int(x["cik_str"])
        for x in get_json("https://www.sec.gov/files/company_tickers.json").values()
    }


def disclosures(source, rows=None):
    for item in get_json(API[source]) if rows is None else rows:
        code = item.get("公司代號") or item["SecuritiesCompanyCode"]
        symbol = code + (".TW" if source == "上市重訊" else ".TWO")
        stamp = datetime.combine(
            roc_date(item["發言日期"]),
            datetime.strptime(str(item["發言時間"]).zfill(6), "%H%M%S").time(),
            TAIPEI,
        )
        title = (item.get("主旨 ") or item["主旨"]).strip()
        kind = (
            "conference"
            if re.search("法說|法人說明|法人座談|投資人說明", title)
            else "disclosure"
        )
        yield "TW", symbol, kind, stamp, source, f"{symbol}/{stamp}/{title}", item


def filings(symbol, cik, start=None):
    cfg = load_yaml(CONFIG_DIR / "events.yaml")
    since = (
        local(start)
        if start
        else pd.Timestamp.now(TAIPEI) - pd.Timedelta(days=cfg["recent_days"])
    )
    time.sleep(0.2)
    history = get_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")[
        "filings"
    ]
    yield from parse_sec(symbol, cik, since, history["recent"])
    for page in history.get("files", []):
        if local(page["filingTo"]) + pd.Timedelta(days=2) < since:
            continue
        time.sleep(0.2)
        yield from parse_sec(
            symbol,
            cik,
            since,
            get_json("https://data.sec.gov/submissions/" + page["name"]),
        )


def parse_sec(symbol, cik, since, recent):
    for i, form in enumerate(recent["form"]):
        if form not in ("8-K", "8-K/A"):
            continue
        stamp = local(recent["acceptanceDateTime"][i])
        if stamp < since:
            continue
        accession = recent["accessionNumber"][i]
        url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{recent['primaryDocument'][i]}"
        yield (
            "US",
            symbol,
            form,
            stamp,
            "SEC",
            accession,
            dict(
                url=url,
                accession=accession,
                items=recent["items"][i],
                description=recent["primaryDocDescription"][i],
            ),
        )


def news(args):
    market, symbol, cfg = args
    return [
        (
            market,
            symbol,
            "news",
            n.published_at,
            "Google RSS",
            n.url,
            dict(title=n.title, url=n.url, publisher=n.source),
        )
        for n in fetch_news(symbol, news_query(symbol, cfg))
        if n.url
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backfill", action="store_true")
    parser.add_argument(
        "--mops", help="上市櫃重訊匯出 CSV，需含發言日期、時間、代號、主旨及符合條款"
    )
    args = parser.parse_args()
    start = (
        load_yaml(CONFIG_DIR / "events.yaml")["backfill_start"]
        if args.backfill
        else None
    )
    stocks = universe()
    db = connect()
    failures = []

    def ingest(label, rows):
        try:
            for row in rows:
                save(db, *row)
        except Exception as exc:
            failures.append((label, type(exc).__name__))

    if args.mops:
        rows = pd.read_csv(args.mops, dtype=str, keep_default_na=False)
        for source, group in rows.groupby("來源"):
            if source not in ("上市重訊", "上櫃重訊") or "符合條款" not in group:
                raise ValueError("來源或條款不完整")
            ingest(source, disclosures(source, group.to_dict("records")))
    for source in ("上市重訊", "上櫃重訊"):
        ingest(source, disclosures(source))
    try:
        mapping = ciks()
    except Exception as exc:
        failures.append(("SEC", type(exc).__name__))
        mapping = {}
    for symbol in stocks["US"]:
        if symbol in mapping:
            ingest("SEC " + symbol, filings(symbol, mapping[symbol], start))
        else:
            failures.append((symbol, "missing_cik"))
    if args.backfill:
        print(
            "SEC",
            db.execute(
                "SELECT min(published_at),count(*) FROM raw WHERE source='SEC'"
            ).fetchone(),
            failures,
        )
        return int(bool(failures))
    queries = load_yaml(CONFIG_DIR / "universe.yaml")
    with ThreadPoolExecutor(4) as pool:
        jobs = [
            (s, pool.submit(news, (m, s, queries)))
            for m, ss in stocks.items()
            for s in ss
        ]
        for s, job in jobs:
            try:
                batch = job.result()
            except (requests.RequestException, ValueError, SyntaxError) as exc:
                failures.append(("RSS " + s, type(exc).__name__))
                continue
            ingest("RSS " + s, batch)
    print(
        datetime.now(TAIPEI),
        db.execute("SELECT source,count(*) FROM raw GROUP BY source").fetchall(),
        failures,
    )
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
