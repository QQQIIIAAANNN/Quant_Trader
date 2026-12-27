"""下載訓練資料：行情、財報、報價，與台股的處置公告和籌碼。可中斷，重跑會接續。

    python -m quant_trader.forecast.download
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from quant_trader.config import FORECAST as CFG
from quant_trader.config import load_yaml
from quant_trader.data.chips import update_chips
from quant_trader.data.disposition import update_dispositions
from quant_trader.data.market import fetch_cached
from quant_trader.data.quotes import futures_codes, taiwan_minutes, update_quotes
from quant_trader.data.reports import update_reports
from quant_trader.data.universe import CACHE, END, PATH, START, bars_for, fetch_delisted, patient, symbols
from quant_trader.forecast.features import clean
from quant_trader.forecast.panel import liquidity_rank, trading_value

WORKERS = 6


def each(job, items):
    """平行處理每一項並回報進度，依序回傳結果。"""
    results = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for result in pool.map(job, items):
            results.append(result)
            if len(results) % 200 == 0:
                print(f"  {len(results)}/{len(items)}", time.strftime("%H:%M"), flush=True)
    return results


def prices():
    """大盤、隔夜來源、ETF 與全部股票的日 K；Yahoo 已無行情的台股（多為下市或合併）改用 FinMind。"""
    data = load_yaml(PATH)
    sources = dict.fromkeys(n for m in CFG["markets"].values() for n in (m["calendar"], *m["closes"], *m["opens"], *m["funds"]))
    names = [*sources, *data["TW"]["listed"], *data["US"]["listed"]]
    empty = each(lambda name: patient(fetch_cached, name, START, END, CACHE).empty, names)
    gone = {n for n, nothing in zip(names, empty) if nothing}
    until = data["TW"]["delisted"] | {s: str(END) for s in data["TW"]["listed"] if s in gone}
    for symbol, day in until.items():
        patient(fetch_delisted, symbol, min(date.fromisoformat(day), END))
    print("行情", len(names), "檔；Yahoo 無資料", len(gone), "檔，FinMind 補", len(until), "檔", flush=True)


def leaders(market):
    """曾是主要股票的代號。"""
    settings = CFG["markets"][market]
    values = {s: trading_value(clean(bars_for(s))) for s in symbols(market)}
    inside = liquidity_rank(values, bars_for(settings["calendar"]).index) <= settings["top"]
    return list(inside.columns[inside.any()])


def main():
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    prices()
    taiwan, america = (leaders(market) for market in ("TW", "US"))
    print("財報", len(taiwan + america), "檔", flush=True)
    each(lambda name: patient(update_reports, name), taiwan + america)
    funds = [name for m in CFG["markets"].values() for name in m["funds"]]
    names = list(dict.fromkeys([*(m["calendar"] for m in CFG["markets"].values()), *funds, *taiwan, *america]))
    print("報價", len(names), "檔", flush=True)
    patient(futures_codes)  # 這兩份各檔共用，先備妥才平行處理
    taiwan_minutes()
    each(lambda name: patient(update_quotes, name), names)
    print("處置", flush=True)
    update_dispositions()
    print("籌碼", len(taiwan), "檔", flush=True)
    each(lambda name: patient(update_chips, name), taiwan)


if __name__ == "__main__":
    main()
