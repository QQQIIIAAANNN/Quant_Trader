"""單次取得公開資訊，合併本機留存的首見紀錄。"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
import logging
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import requests
from urllib3.util.retry import Retry

from quant_trader.config import CONFIG_DIR, load_yaml, tradable_tickers

from . import TAIPEI
from .events import RSS, API, api_items, candidates, decision, merge, priority, rss_items, status_for
from .language import screen
from .turnover import SOURCES, rank

log = logging.getLogger(__name__)


def fetch(url):
    retry = Retry(total=2, backoff_factor=1, status_forcelist=(500, 502, 503, 504),
                  respect_retry_after_header=False, raise_on_status=False)
    with requests.Session() as session:
        session.mount("https://", requests.adapters.HTTPAdapter(max_retries=retry))
        response = session.get(url, timeout=(6, 30), headers={
            "User-Agent": "QuantTrader research (https://github.com/QQQIIIAAANNN/Quant_Trader)"})
        response.raise_for_status()
        return response.content


def settings():
    cfg = load_yaml(CONFIG_DIR / "monitor.yaml")
    universe = load_yaml(CONFIG_DIR / "universe.yaml")
    watch = set(cfg["watch"])
    watch.update(s.split(".")[0] for s in tradable_tickers(universe) if s.endswith((".TW", ".TWO")))
    aliases = [v for k, v in universe["news_queries"].items() if k.endswith((".TW", ".TWO"))]
    cfg["topics"]["AI 供應鏈"] += "|" + "|".join(map(re.escape, aliases))
    return cfg, watch


def collect(days, news_only, cfg, watch):
    feeds = RSS | API
    if not news_only:
        feeds.update(SOURCES)
    items, quotes, status = [], {}, {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = {name: pool.submit(fetch, url) for name, url in feeds.items()}
        for name, job in jobs.items():
            try:
                raw = job.result()
                now = datetime.now(TAIPEI)
                if name in SOURCES:
                    quotes[name] = json.loads(raw)
                    status[name] = f"{len(quotes[name])} 列"
                    continue
                records = rss_items(raw) if name in RSS else api_items(name, json.loads(raw), watch)
                batch = list(candidates(name, records, cfg, now - timedelta(days=days), now))
                status[name] = f"{len(batch)} 則入選"
                items.extend(batch)
            except (requests.RequestException, ValueError, ET.ParseError, KeyError, TypeError, IndexError) as exc:
                reason = f"HTTP {exc.response.status_code}" if isinstance(exc, requests.HTTPError) and exc.response is not None else type(exc).__name__
                status[name] = f"失敗 · {reason}"
                log.warning("%s %s", name, status[name])
    return items, quotes, status


def enrich(rows, status):
    for row in rows:
        if row["source"] != "Fed" or row["evidence"] or "FOMC statement" not in row["title"]:
            continue
        if not re.fullmatch(r"https://www\.federalreserve\.gov/newsevents/pressreleases/monetary\d{8}[a-z]\.htm", row["url"]):
            continue
        try:
            body = fetch(row["url"]).decode("utf-8", errors="replace")
            row.update(evidence=decision("Fed", body), evidence_seen=datetime.now(TAIPEI).isoformat())
        except requests.RequestException:
            status["Fed 決議原文"] = "失敗 · 僅有標題"


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def run(directory: Path, reports: Path, days=14, news_only=False, model=None):
    directory.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    events_file = directory / "events.json"
    history = json.loads(events_file.read_text(encoding="utf-8")) if events_file.exists() else []
    cfg, watch = settings()
    items, quotes, status = collect(days, news_only, cfg, watch)
    history = merge(history, items)
    now = datetime.now(TAIPEI)
    rows = [r for r in history if now - timedelta(days=days) <= datetime.fromisoformat(r["published"]) <= now]
    enrich(rows, status)
    write_json(events_file, history)
    if model:
        try:
            screen(rows, model)
            write_json(events_file, history)
            status["本機 LLM"] = "完成"
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            status["本機 LLM"] = f"失敗 · {type(exc).__name__}"
            log.warning("語言模型無法使用，保留規則結果。%s", status["本機 LLM"])
    rows = [dict(r, status=status_for(r["source"], r["title"], cfg)) for r in rows
            if not re.search(cfg["noise"], r["title"], re.I)]
    for row in rows:
        row["priority"] = priority(row, cfg)
    path = directory / "market.json"
    market = None
    if news_only and path.exists():
        market = json.loads(path.read_text(encoding="utf-8"))
    elif not news_only:
        try:
            stocks, sectors = rank(quotes)
            day = stocks.date.iloc[0]
            if day > now.date().isoformat() or (day == now.date().isoformat() and now.hour < 14):
                raise ValueError("尚未收盤或行情日期在未來")
            folder = directory / day
            folder.mkdir(exist_ok=True)
            stocks.to_csv(folder / "stocks.csv", index=False, encoding="utf-8-sig")
            sectors.to_csv(folder / "sectors.csv", index=False, encoding="utf-8-sig")
            market = dict(day=day, seen=now.isoformat(), count=len(stocks), total=int(stocks.TradeValue.sum()),
                          sectors=json.loads(sectors.to_json(orient="records")),
                          stocks=json.loads(stocks.head(50).to_json(orient="records")))
            write_json(path, market)
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            status["成交排行"] = f"失敗 · {exc}"
            log.warning("無法合併市場行情 %s", exc)
    data = dict(events=rows, market=market, status=status, days=days, stamp=datetime.now(TAIPEI).isoformat())
    print(f"觀察期間共 {len(rows)} 則，來源狀態 {status}")
    template = Path(__file__).with_name("monitor.html").read_text(encoding="utf-8")
    output = reports / "monitor.html"
    payload = json.dumps(data, allow_nan=False, ensure_ascii=False).replace("<", r"\u003c")
    output.write_text(template.replace("__DATA__", payload), encoding="utf-8")
    print(output)
    if (not news_only and market is None) or all(status.get(k, "失敗").startswith("失敗") for k in RSS | API):
        raise SystemExit(1)
