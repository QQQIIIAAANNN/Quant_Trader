"""指定觀察名單，按分鐘寫入獨立資料庫。沒有委託或帳戶權限。"""
import argparse
import sqlite3
import time
from contextlib import closing
from pathlib import Path

if __package__:
    from .intraday import observation
    from .quotes import QuoteFeed
else:
    from intraday import observation
    from quotes import QuoteFeed

SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    ticker TEXT, observed_at INTEGER, source TEXT, status TEXT,
    quote_time INTEGER, price REAL, minute INTEGER, day TEXT, phase TEXT,
    bar_end INTEGER, bar_close REAL, base REAL, change REAL, volume_ratio REAL,
    threshold REAL, side TEXT, alert INTEGER,
    PRIMARY KEY (ticker, observed_at)
);
"""


def record(db, ticker, q, now):
    """只記當次所見。過去事件不能因重啟、回補或延遲而變成新警示。"""
    q = q or {}
    view = observation(q, now) if q else {"status": "offline"}
    latest = view["latest"] if view["status"] == "recent" else {}
    triggered = bool(latest.get("side") and view["events"] and view["events"][-1]["end"] == latest["end"])
    with db:
        if triggered:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("""SELECT 1 FROM observations WHERE ticker=? AND observed_at BETWEEN ? AND ?
                                  AND source=? AND side=? AND phase=? AND alert=1 AND bar_end>? LIMIT 1""",
                               (ticker, now - 1920, now, q["source"], latest["side"], latest["phase"],
                                latest["end"] - 1800)).fetchone()
            triggered = prior is None
        db.execute("INSERT OR IGNORE INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (ticker, now, q.get("source"), view["status"], q.get("time"), q.get("price"),
                    int(q.get("minute", False)), view.get("day"), view.get("phase"),
                    latest.get("end"), latest.get("price"), latest.get("base"), latest.get("change"),
                    latest.get("ratio"), latest.get("limit"), latest.get("side"), int(triggered)))
    return view["status"], latest.get("side") if triggered else None


def watch(path, symbols, rounds):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for ticker in symbols:
            if not db.execute("SELECT 1 FROM instruments WHERE ticker=? LIMIT 1", (ticker,)).fetchone():
                raise ValueError(f"查無標的 {ticker}")
    feed = QuoteFeed()
    with closing(sqlite3.connect(path.with_name("intraday.sqlite"))) as db:
        db.executescript(SCHEMA)
        for i in range(rounds):
            start = time.monotonic()
            for ticker in symbols:
                q = feed.get(ticker)
                now = int(time.time())
                status, alert = record(db, ticker, q, now)
                print(now, ticker, status, alert or "", flush=True)
            if i + 1 < rounds:
                time.sleep(max(0, start + 60 - time.monotonic()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("symbols", nargs="+", help="SQLite 既有標的，例如 2330.TW SPY")
    parser.add_argument("--rounds", default=1, type=int, help="每分鐘一輪，預設只查一次")
    args = parser.parse_args()
    folder = Path("data") if __package__ else Path(__file__).resolve().parent
    if args.rounds <= 0:
        parser.error("輪數須為正整數")
    try:
        watch(folder / "dashboard.sqlite", list(dict.fromkeys(s.upper() for s in args.symbols)), args.rounds)
    except (ValueError, sqlite3.Error) as e:
        parser.error(str(e))
