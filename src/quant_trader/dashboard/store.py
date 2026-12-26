"""獨立的 SQLite 行情快取與不可覆寫的預測紀錄。"""

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pandas as pd
import requests

from quant_trader.config import resolve_path
from quant_trader.data.sessions import following_days, schedule
from quant_trader.forecast import snapshot

from . import market


class Store:
    def __init__(self, path=None):
        self.path = path or resolve_path("data/forecast_dashboard.sqlite")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS history (
                    symbol TEXT PRIMARY KEY, updated TEXT NOT NULL, bars TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS forecasts (
                    id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, model TEXT NOT NULL,
                    revision TEXT NOT NULL, created TEXT NOT NULL, received TEXT NOT NULL,
                    source TEXT NOT NULL, doc TEXT NOT NULL,
                    UNIQUE(symbol, model, revision, created)
                );
                CREATE TABLE IF NOT EXISTS outcomes (
                    forecast_id INTEGER NOT NULL REFERENCES forecasts(id),
                    horizon INTEGER NOT NULL, day TEXT NOT NULL, actual REAL NOT NULL, observed TEXT NOT NULL,
                    PRIMARY KEY(forecast_id, horizon)
                );
            """)

    def connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def prices(self, symbol, refresh=False, now=None):
        now = now or datetime.now(UTC)
        name = market.market_of(symbol)
        expected = market.last_close(name, now)
        with closing(self.connect()) as db:
            cache = db.execute("SELECT updated, bars FROM history WHERE symbol=?", (symbol,)).fetchone()
        updated, bars = (cache[0], json.loads(cache[1])) if cache else (None, [])
        warning = None
        stale = not bars or bars[-1]["day"] < expected
        if refresh or not cache or (stale and now - datetime.fromisoformat(updated) > timedelta(minutes=5)):
            try:
                new = market.history(symbol, now)
                if bars and new[-1]["day"] < bars[-1]["day"]:
                    raise ValueError("行情來源落後")
                content = json.dumps(new, allow_nan=False)
                bars, updated = new, now.isoformat()
                with closing(self.connect()) as db, db:
                    db.execute(
                        """INSERT INTO history VALUES(?,?,?) ON CONFLICT(symbol) DO UPDATE SET
                                  updated=excluded.updated, bars=excluded.bars WHERE updated < excluded.updated""",
                        (symbol, updated, content),
                    )
            except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as error:
                if not bars:
                    raise ValueError(f"{symbol} 暫時無法取得完整日線，請稍後再試") from error
                warning = "更新失敗，沿用先前快取"
        return dict(symbol=symbol, market=name, bars=bars, updated=updated, expected=expected, warning=warning)

    def save(self, doc, source="import", now=None):
        received = now or datetime.now(UTC)
        content = snapshot.encode(doc)
        name = market.market_of(doc["symbol"])
        days = schedule(name)
        day = doc["as_of"]
        created = pd.Timestamp(doc["created_at"]).tz_convert("UTC")
        if day not in days.index or not days.loc[day, "close"] <= created <= received:
            raise ValueError("預測時間須在基準日收盤後，且不能晚於平台接收時間")
        key = (doc["symbol"], doc["model"], doc["revision"], created.isoformat())
        with closing(self.connect()) as db, db:
            cur = db.execute(
                """INSERT OR IGNORE INTO forecasts(symbol, model, revision, created, received, source, doc)
                                VALUES(?,?,?,?,?,?,?)""",
                (*key, received.isoformat(), source, content),
            )
            row = db.execute(
                """SELECT id, doc FROM forecasts WHERE symbol=? AND model=? AND revision=? AND created=?""", key
            ).fetchone()
            if row[1] != content:
                raise ValueError("同一模型版本與時間已有不同預測，禁止覆寫")
            return dict(id=row[0], symbol=doc["symbol"], inserted=bool(cur.rowcount))

    def saved_symbols(self):
        with closing(self.connect()) as db:
            return [
                row[0]
                for row in db.execute("SELECT symbol FROM forecasts GROUP BY symbol ORDER BY max(id) DESC")
                if row[0] in market.symbols()
            ]

    def records(self, symbol):
        with closing(self.connect()) as db:
            rows = db.execute(
                """SELECT id, received, source, doc FROM forecasts
                                 WHERE symbol=? ORDER BY created DESC, id DESC""",
                (symbol,),
            ).fetchall()
        return [dict(id=i, received=received, source=source, doc=json.loads(doc)) for i, received, source, doc in rows]

    def settle(self, symbol, records, bars):
        """第一次核對成功就保存結果，之後還原價變動不回寫已公布的成績。"""
        if not records:
            return []
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            known = {
                (i, h): (day, actual)
                for i, h, day, actual in db.execute(
                    """SELECT forecast_id, horizon, day, actual FROM outcomes JOIN forecasts ON id=forecast_id
                   WHERE symbol=?""",
                    (symbol,),
                )
            }
            scores = review(records, bars, market.market_of(symbol), known)
            observed = datetime.now(UTC).isoformat()
            new = [
                (r["id"], t["days"], o["day"], o["actual"], observed)
                for r in records
                if not r["excluded"]
                for t, o in zip(r["doc"]["targets"], r["outcomes"])
                if o["actual"] is not None and (r["id"], t["days"]) not in known
            ]
            db.executemany("INSERT INTO outcomes VALUES(?,?,?,?,?)", new)
            return scores


def review(records, bars, name, settled=None):
    """只計入隔日開盤前發出且已入庫的最後一筆。基準價格改變或日線缺漏就暫停計分。"""
    settled = settled or {}
    prices = {b["day"]: b["close"] for b in bars}
    used = set()
    scores = {}
    for item in records:
        doc = item["doc"]
        day = doc["as_of"]
        future = following_days(name, day)
        key = (doc["model"], doc["revision"], day)
        aligned = day in prices and abs(prices[day] / doc["close"] - 1) <= 1e-4
        reason = ""
        if pd.Timestamp(item["received"]) >= future.open.iloc[0]:
            reason = "開盤後才入庫"
        elif key in used:
            reason = "已採較晚的盤前版本"
        else:
            used.add(key)
            if not aligned and (item["id"], 1) not in settled:
                reason = "基準價不符或缺少行情"
        item["aligned"] = aligned
        item["excluded"] = reason
        dates = future.index.strftime("%Y-%m-%d").tolist()
        item["outcomes"] = []
        for row in doc["targets"]:
            h = row["days"]
            actual = prices[dates[h - 1]] if aligned and all(d in prices for d in dates[:h]) else None
            target, actual = settled.get((item["id"], h), (dates[h - 1], actual))
            item["outcomes"].append(dict(day=target, actual=actual))
            if reason or actual is None or h not in snapshot.TRENDS:
                continue
            entry = scores.setdefault(
                (*key[:2], h), dict(model=key[0], revision=key[1], days=h, n=0, hits=0, covered=0, error=0.0, brier=0.0)
            )
            entry["n"] += 1
            rose = actual > doc["close"]
            entry["hits"] += int((row["up"] > 0.5) == rose)
            entry["brier"] += (row["up"] - int(rose)) ** 2
            entry["covered"] += int(row["p10"] <= actual <= row["p90"])
            entry["error"] += abs(row["close"] / actual - 1)
    return list(scores.values())
