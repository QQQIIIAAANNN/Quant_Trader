"""交易儀表板。歷史庫唯讀，前瞻模擬另存。網頁與 SQLite API 同源，獨立執行只需 Python 標準函式庫。"""
import argparse
import json
import sqlite3
import time
import zlib
from contextlib import closing
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

if __package__:
    from .practice import Practice
    from .quotes import QuoteFeed
    from .intraday import observation
else:
    from practice import Practice
    from quotes import QuoteFeed
    from intraday import observation


def performance(curve, column):
    start, end = curve[0], curve[-1]
    days = (date.fromisoformat(end["day"]) - date.fromisoformat(start["day"])).days
    growth = end[column] / start[column]
    peak = start[column]
    drawdown = 0
    for point in curve:
        peak = max(peak, point[column])
        drawdown = min(drawdown, point[column] / peak - 1)
    return dict(total=growth - 1, cagr=growth ** (365.25 / days) - 1 if days >= 365 else None,
                drawdown=drawdown)


def account(db, run, through):
    curve = [dict(r) for r in db.execute(
        "SELECT day,equity,benchmark FROM daily WHERE run=? AND day<=? ORDER BY day", (run, through))]
    if not curve:
        raise ValueError("此日期以前沒有交易日")
    day = curve[-1]["day"]
    balance = dict(db.execute("SELECT * FROM daily WHERE run=? AND day=?", (run, day)).fetchone())
    for key in ("holdings", "orders"):
        balance[key] = json.loads(balance[key])
    fills = [dict(r) for r in db.execute(
        "SELECT * FROM fills WHERE run=? AND day<=? ORDER BY day DESC,rowid", (run, day))]
    instruments = [dict(r) for r in db.execute(
        "SELECT ticker,name,sector,first FROM instruments WHERE run=? ORDER BY ticker", (run,))]
    for item in instruments:
        if item["first"] and item["first"] > day:
            item["first"] = None
    return dict(curve=curve, balance=balance, fills=fills, instruments=instruments,
                active=performance(curve, "equity"), passive=performance(curve, "benchmark"))


def query(db, route, params):
    if route == "/api/runs":
        return [dict(r) for r in db.execute("SELECT * FROM runs ORDER BY rowid")]
    if route == "/api/instruments":
        market = params.get("market")
        if market not in ("TW", "US"):
            raise ValueError("市場錯誤")
        rows = db.execute("""SELECT ticker, COALESCE(MAX(CASE WHEN profile='broad' THEN NULLIF(name,'') END),MAX(name)) AS name
                             FROM instruments JOIN runs ON run=id WHERE market=? GROUP BY ticker ORDER BY ticker""",
                          (market,))
        return [dict(r) for r in rows]
    if route == "/api/quote":
        ticker = params.get("ticker")
        if not db.execute("SELECT 1 FROM instruments WHERE ticker=? LIMIT 1", (ticker,)).fetchone():
            raise ValueError("查無標的")
        return ticker
    run = params.get("run")
    meta = db.execute("SELECT end,updated FROM runs WHERE id=?", (run,)).fetchone()
    if not meta:
        raise ValueError("找不到策略")
    day = date.fromisoformat(params.get("day") or meta["end"]).isoformat()
    if route == "/api/account":
        return dict(updated=meta["updated"], **account(db, run, day))
    if route == "/api/chart":
        row = db.execute("SELECT bars FROM candles WHERE run=? AND ticker=?", (run, params.get("ticker"))).fetchone()
        bars = json.loads(zlib.decompress(row[0])) if row else []
        return dict(updated=meta["updated"], bars=[[r[0][:10], *r[1:]] for r in bars if r[0][:10] <= day])
    raise ValueError("查詢項目不明")


def swing_query(path, params):
    key = tuple(params.get(k) for k in ("market", "pool", "sample"))
    where = " WHERE market=? AND pool=? AND sample=?"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = [dict(r) for r in db.execute("SELECT * FROM results" + where + " ORDER BY rowid", key)]
        if not rows:
            raise ValueError("查無月調倉研究")
        trades = db.execute("SELECT * FROM trades" + where + " AND method=? AND stop=? ORDER BY rowid DESC",
                            (*key, params.get("method"), params.get("stop")))
        return dict(results=rows, trades=[dict(r) for r in trades])


def handler(path, report=None, practice=None):
    practice = practice or Practice(path.parent)
    feed = QuoteFeed()
    swing = path.with_name("swing.sqlite")

    class Dashboard(BaseHTTPRequestHandler):
        def respond(self, content, mime, status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def send_json(self, value, status=200):
            self.respond(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                    separators=(",", ":")).encode(), "application/json", status)

        def do_POST(self):
            if self.path != "/api/practice":
                return self.send_json({"error": "無此操作"}, 404)
            host = self.headers.get("Host")
            port = self.server.server_port
            if (self.server.server_address[0] != "127.0.0.1" or self.client_address[0] != "127.0.0.1"
                    or host not in (f"127.0.0.1:{port}", f"localhost:{port}")
                    or self.headers.get("Origin") != "http://" + host
                    or self.headers.get("Content-Type") != "application/json"
                    or self.headers.get("X-Quant-Practice") != "1"):
                return self.send_json({"error": "僅限本機同源模擬操作"}, 403)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 256:
                    raise ValueError()
                args = json.loads(self.rfile.read(size))
                if set(args) != {"market", "mode"}:
                    raise ValueError()
                practice.control(args["market"], args["mode"])
                self.send_json({"ok": True})
            except (TypeError, ValueError, KeyError):
                self.send_json({"error": "請確認研究時效、模式與帳戶狀態"}, 400)
            except (OSError, sqlite3.Error):
                self.send_json({"error": "虛擬帳戶無法寫入"}, 503)

        def do_GET(self):
            url = urlsplit(self.path)
            available = report and report.is_file()
            if url.path in ("/", "/dashboard.html"):
                html = Path(__file__).with_name("live.html").read_text(encoding="utf-8")
                html = html.replace("__SWING__", "" if swing.is_file() else "hidden")
                return self.respond(html.replace("__REPORT__", "" if available else "hidden").encode(), "text/html")
            if url.path == "/practice":
                return self.respond(Path(__file__).with_name("practice.html").read_bytes(), "text/html")
            if url.path == "/swing" and swing.is_file():
                return self.respond(Path(__file__).with_name("swing.html").read_bytes(), "text/html")
            if url.path == "/research" and available:
                html = report.read_text(encoding="utf-8")
                link = '<a href="/" style="color:#92ebd4">← 交易總覽</a>'
                return self.respond(html.replace("<header><div>", "<header><div>" + link, 1).encode(), "text/html")
            if url.path not in {"/api/runs", "/api/account", "/api/chart", "/api/instruments", "/api/quote", "/api/swing", "/api/practice"}:
                return self.send_json({"error": "找不到頁面"}, 404)
            try:
                params = {k: v[0] for k, v in parse_qs(url.query, max_num_fields=6).items()}
                if url.path == "/api/practice":
                    return self.send_json(practice.read(params.get("market")))
                if url.path == "/api/swing":
                    return self.send_json(swing_query(swing, params))
                with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                    db.row_factory = sqlite3.Row
                    db.execute("BEGIN")
                    result = query(db, url.path, params)
                if url.path == "/api/quote":
                    result = feed.get(result)
                    if result is None:
                        return self.send_json({"error": "暫時無報價，請確認網路或行情權限後重試。"}, 503)
                    now = int(time.time())
                    result = dict(result, now=now, technical=observation(result, now))
                    result.pop("bars", None)
                self.send_json(result)
            except ValueError:
                self.send_json({"error": "請確認策略與查詢日期"}, 400)
            except (sqlite3.Error, zlib.error):
                self.send_json({"error": "資料庫暫時無法讀取，請重新整理"}, 503)

    return Dashboard


def serve(path, report, host="127.0.0.1", port=3000):
    if not path.is_file():
        raise SystemExit("缺少 dashboard.sqlite，請先執行 python -m quant_trader.cli refresh-db")
    practice = Practice(path.parent)
    with ThreadingHTTPServer((host, port), handler(path, report, practice)) as http:
        if http.server_address[0] == "127.0.0.1":
            practice.start()
        print(f"Quant Trader  http://{host}:{http.server_port}/", flush=True)
        http.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=3000)
    folder = Path(__file__).resolve().parent
    serve(folder / "dashboard.sqlite", folder / "research.html", port=parser.parse_args().port)
