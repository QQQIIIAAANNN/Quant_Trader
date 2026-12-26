"""本機預測平台。HTTP 只接受允許清單內的股票、模型名稱與純數值 JSON。"""

import json
import logging
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from quant_trader.config import FORECAST, resolve_path
from quant_trader.forecast import snapshot

from . import market
from .store import Store, review

STATIC = Path(__file__).parent / "static"
ASSETS = {
    "/": "index.html",
    "/app.js": "app.js",
    "/chart.js": "chart.js",
    "/style.css": "style.css",
    "/logo.svg": "logo.svg",
}
MIME = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}
INFERENCE = threading.Lock()


def options(symbol):
    name = market.market_of(symbol)
    panel = resolve_path("data/forecast")
    needed = [panel / f"{name}_gaps.parquet"]
    if name == "US":
        needed.append(panel / "US.npz")
    common = [path.name for path in needed if not path.is_file()]
    if not find_spec("torch"):
        common.append("PyTorch")
    models = []
    for run, settings in FORECAST["runs"].items():
        if settings["arm"] == "generative":
            continue
        missing = [] if snapshot.model_path(run).is_file() else ["model.pt"]
        models.append(dict(name=run, missing=missing + common, default=run == FORECAST["live"]))
    return sorted(models, key=lambda x: not x["default"])


def run_model(store, symbol, run):
    name = market.market_of(symbol)
    if symbol in market.BENCHMARKS:
        raise ValueError("ETF 僅提供行情與歷史分布")
    selected = next((m for m in options(symbol) if m["name"] == run), None)
    if not selected or selected["missing"]:
        raise ValueError("請先確認本機的模型權重與資料已備妥")
    if not INFERENCE.acquire(blocking=False):
        raise ValueError("已有預測執行中，請等候完成")
    try:
        from quant_trader.forecast import predict

        version = snapshot.revision(run)
        results = predict.infer([symbol], run)
        (doc,) = predict.snapshots(results, run, version)
        if doc["as_of"] != market.last_close(name, datetime.now(UTC)):
            raise ValueError("輸入未對齊最近收盤日，請更新行情後重試")
        return store.save(doc, "local")
    finally:
        INFERENCE.release()


def view(store, symbol, refresh=False):
    name = market.market_of(symbol)
    records = store.records(symbol)
    try:
        data = store.prices(symbol, refresh)
    except ValueError as exc:
        data = dict(
            symbol=symbol,
            market=name,
            bars=[],
            updated=None,
            warning=str(exc),
            expected=market.last_close(name, datetime.now(UTC)),
        )
    bars = data["bars"]
    data.update(
        reference=market.reference(bars, name),
        models=options(symbol),
        records=records,
        saved=store.saved_symbols(),
        scores=review(records, bars, name),
        benchmark=symbol in market.BENCHMARKS,
    )
    return data


class Handler(BaseHTTPRequestHandler):
    def send_content(self, content, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'; object-src 'none'",
        )
        self.end_headers()
        self.wfile.write(content)

    def reply(self, data, status=200):
        self.send_content(json.dumps(data, ensure_ascii=False, allow_nan=False).encode(), "application/json", status)

    def handle_api(self):
        host = self.headers.get("Host")
        allowed = {f"{name}:{self.server.server_port}" for name in ("localhost", "127.0.0.1")}
        if host not in allowed or self.headers.get("Origin", "http://" + host) != "http://" + host:
            return self.reply({"error": "僅限本機存取"}, 403)
        url, store = urlsplit(self.path), self.server.store
        if self.command == "GET":
            if url.path in ASSETS:
                path = STATIC / ASSETS[url.path]
                return self.send_content(path.read_bytes(), MIME[path.suffix])
            if url.path == "/api/catalog":
                return self.reply(dict(symbols=market.symbols(), live=FORECAST["live"]))
            if url.path == "/api/view":
                args = parse_qs(url.query)
                symbol = args.get("symbol", [""])[0]
                return self.reply(view(store, symbol, args.get("refresh") == ["1"]))
        elif self.command == "POST":
            size = int(self.headers.get("Content-Length", -1))
            if self.headers.get_content_type() != "application/json" or not 0 < size <= snapshot.MAX_BYTES:
                return self.reply({"error": "限 64 KB 內的 JSON 檔案"}, 400)
            doc = json.loads(self.rfile.read(size).decode("utf-8-sig"))
            if url.path == "/api/import":
                return self.reply(store.save(doc))
            if url.path == "/api/run" and type(doc) is dict:
                return self.reply(run_model(store, doc.get("symbol"), doc.get("run")))
        return self.reply({"error": "查無此項目"}, 404)

    def do_GET(self):
        try:
            self.handle_api()
        except (json.JSONDecodeError, UnicodeError, RecursionError, OverflowError):
            self.reply({"error": "無法讀取 JSON，請確認檔案與編碼"}, 400)
        except ValueError as exc:
            self.reply({"error": str(exc)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            logging.exception("平台執行失敗")
            self.reply({"error": "執行失敗，請檢查伺服器紀錄、連線與本機檔案"}, 500)

    do_POST = do_GET


def server(port, store=None):
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    httpd.store = store or Store()
    return httpd
