"""台股 E1 收盤後、次日開盤前的獨立候選產生器。"""

import argparse
import time

import exchange_calendars as xc
import pandas as pd
import requests

from quant_trader.config import CONFIG_DIR, load_yaml, resolve_path
from quant_trader.data.events import local, universe
from quant_trader.data.fundamentals import load, refresh
from quant_trader.strategy.candidates import publish
from quant_trader.strategy.event import revenue, candidates


def current_window(now):
    exchange = xc.get_calendar("XTAI")
    stamp = local(now)
    date = stamp.tz_localize(None).normalize()
    day = exchange.date_to_session(date, direction="previous")
    if stamp < exchange.session_close(day):
        day = exchange.previous_session(day)
    following = exchange.next_session(day)
    if stamp >= exchange.session_open(following):
        raise ValueError("盤中不回填已開盤的訊號")
    return pd.DatetimeIndex([day, following])


def build(history, stamp):
    calendar = current_window(stamp)
    rows = []
    for _, frame in history[history.kind == "MonthRevenue"].groupby("symbol"):
        frame = frame[frame.available_at <= local(stamp)]
        for r in revenue(frame, exits=True):
            rows.append(dict(r, rule="E1_positive", days=5, action="exit"))
        rows.extend(
            r for r in revenue(frame) if r["rule"] == "E1_positive" and r["days"] == 5
        )
    return candidates(rows, "TW", calendar)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="先更新 FinMind 月營收")
    args = parser.parse_args()
    paper = load_yaml(CONFIG_DIR / "settings_paper.yaml")
    if paper["version"] != 1 or "E1" not in paper["sleeves"]["TW"]:
        raise ValueError("此指令僅適用已選定 E1 的 v1")
    stamp = pd.Timestamp.now("Asia/Taipei")
    day = current_window(stamp)[0]
    dest = resolve_path(f"data/candidates/E1/TW_{day.date()}.parquet")
    symbols = universe()["TW"]
    if args.refresh:
        for s in symbols:
            try:
                refresh("TW", s, "MonthRevenue")
            except (requests.RequestException, ValueError, KeyError) as exc:
                print(s, type(exc).__name__)
                if isinstance(exc, requests.HTTPError) and exc.response.status_code in (
                    402,
                    429,
                ):
                    break
            time.sleep(0.5)
    end = pd.Timestamp.now("Asia/Taipei")
    if day != current_window(end)[0]:
        raise ValueError("跨交易時段，停止發布")
    history = load("TW", symbols, end)
    monthly = history[history.kind == "MonthRevenue"]
    if monthly.empty:
        print("無月營收，保留原檔")
        return 1
    frame = build(monthly, end)
    if dest.exists():
        prior = pd.read_parquet(dest)
        if not prior.empty:
            frame = pd.concat([prior, frame], ignore_index=True).drop_duplicates(
                ["symbol", "sleeve"], keep="last"
            )
    publish(frame, "TW", "E1", [day])
    print(
        day.date(), "可讀月營收檔數", monthly.symbol.nunique(), "候選與失效", len(frame)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
