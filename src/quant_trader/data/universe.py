"""股票池與行情快照：台股全部上市櫃普通股（含 2004 年後下市）、美股市值 10 億美元以上普通股。

    python -m quant_trader.data.universe download   # 可中斷，重跑會接續

下市台股以 FinMind 未還原日線補上，單日漲跌超過 11% 視為公司行動不計報酬。
"""

import argparse
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd
import requests
import yaml
from yfinance.exceptions import YFRateLimitError

from quant_trader.config import CONFIG_DIR, FORECAST, load_yaml, resolve_path
from quant_trader.data.market import COLUMNS, clean_ohlcv, fetch_cached
from quant_trader.data.store import _safe_name

PATH = CONFIG_DIR / "universe_wide.yaml"
CACHE = resolve_path("data/cache")
START, END = FORECAST["history"], FORECAST["end"]
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
EXCLUDED = re.compile(r"ETF|ETN|存託|受益|指數|Index|所有證券")
NOT_COMMON = re.compile(r"ETF|Fund|Trust|Notes|Bond|Warrant|Right|Unit|Preferred|Depositary Share", re.I)
LIMIT_MOVE = 0.11  # 台股漲跌幅上限 10%（2015 年前 7%）


def finmind(dataset, **params):
    token = os.environ.get("FINMIND_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    r = requests.get(FINMIND_URL, params=dict(dataset=dataset, **params), headers=headers, timeout=60)
    r.raise_for_status()
    return pd.DataFrame(r.json()["data"])


def build():
    """重建股票清單 config/universe_wide.yaml。"""
    info = finmind("TaiwanStockInfo")
    common = info[info.stock_id.str.fullmatch(r"[1-9]\d{3}") & info.type.isin(["twse", "tpex"])]
    common = common[~common.industry_category.str.contains(EXCLUDED) & ~common.stock_id.str.startswith("91")]
    suffix = {"twse": ".TW", "tpex": ".TWO"}
    listed = sorted({f"{r.stock_id}{suffix[r.type]}" for r in common.itertuples()})
    codes = {s.split(".")[0] for s in listed}
    gone = finmind("TaiwanStockDelisting")
    gone = gone[gone.stock_id.str.fullmatch(r"[1-9]\d{3}") & (gone.date >= "2004-01-01")]
    gone = gone[~gone.stock_id.isin(codes) & ~gone.stock_id.str.startswith("91")]
    delisted = {f"{r.stock_id}.TW": r.date for r in gone.drop_duplicates("stock_id", keep="last").itertuples()}

    us = finmind("USStockInfo")
    us["MarketCap"] = pd.to_numeric(us.MarketCap, errors="coerce")
    us = us[
        ~us.stock_name.str.contains(NOT_COMMON)
        & ~us.Subsector.isin(["ETF", "Blank Checks"])
        & (us.MarketCap >= 1e9)
        & us.stock_id.str.fullmatch(r"[A-Z]+(\.[A-Z])?")
    ]
    data = dict(
        retrieved=str(date.today()),
        sources=dict(TW="FinMind TaiwanStockInfo、TaiwanStockDelisting", US="FinMind USStockInfo，市值 ≥ 10 億美元"),
        TW=dict(listed=listed, delisted=delisted),
        US=dict(listed=sorted(us.stock_id.str.replace(".", "-", regex=False).unique())),
    )
    PATH.write_text(yaml.safe_dump(data, allow_unicode=True, width=120), encoding="utf-8")


def symbols(market):
    data = load_yaml(PATH)[market]
    return data["listed"] + list(data.get("delisted", {}))


def neutralize_actions(frame):
    """未還原價遇減資、除權會跳空；超過漲跌幅上限的單日變動改為零報酬，之前價格等比例調整。"""
    change = frame.close / frame.close.shift() - 1
    factor = pd.Series(1.0, index=frame.index)
    for day in change.index[change.abs() > LIMIT_MOVE]:
        ratio = frame.close.shift().loc[day] / frame.close.loc[day]
        factor.loc[:day] = factor.loc[:day] / ratio
        factor.loc[day] *= ratio  # 跳空當日本身維持原價
    adjusted = frame.copy()
    for col in ("open", "high", "low", "close"):
        adjusted[col] = frame[col] * factor
    return adjusted


def fetch_delisted(symbol, until):
    path = CACHE / f"finmind_{symbol}_{START}_{until}.parquet"
    if path.exists():
        return
    raw = finmind("TaiwanStockPrice", data_id=symbol.split(".")[0], start_date=str(START), end_date=str(until))
    frame = pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], name="date"), dtype=float)
    if not raw.empty:
        raw = raw[raw.close > 0]
        frame = pd.DataFrame(
            dict(open=raw.open, high=raw["max"], low=raw["min"], close=raw.close, volume=raw.Trading_Volume),
            index=pd.DatetimeIndex(pd.to_datetime(raw.date), name="date"),
        ).astype(float)
        frame = neutralize_actions(frame)
    CACHE.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)


def patient(fetch, *args):
    """來源限流時等待後重試。"""
    while True:
        try:
            return fetch(*args)
        except YFRateLimitError:
            time.sleep(120)
        except requests.HTTPError as e:
            if e.response.status_code not in (402, 429):
                raise
            print("FinMind 額度用完，等待", time.strftime("%H:%M"), flush=True)
            time.sleep(600)


def download():
    data = load_yaml(PATH)
    indices = [name for m in FORECAST["markets"].values() for name in (m["calendar"], *m["leads"])]
    names = [*dict.fromkeys(indices), *data["TW"]["listed"], *data["US"]["listed"]]
    empty = []

    def one(name):
        if patient(fetch_cached, name, START, END, CACHE).empty:
            empty.append(name)

    with ThreadPoolExecutor(6) as pool:
        for i, _ in enumerate(pool.map(one, names), 1):
            if i % 200 == 0:
                print(i, "/", len(names), time.strftime("%H:%M"), flush=True)
    # Yahoo 已無行情的台股（多為近年下市或合併）改用 FinMind
    until = data["TW"]["delisted"] | {s: str(END) for s in empty if s in set(data["TW"]["listed"])}
    for symbol, day in until.items():
        patient(fetch_delisted, symbol, min(date.fromisoformat(day), END))
    print("完成；Yahoo 無資料", len(empty), "檔，FinMind 補", len(until), "檔")


def bars_for(symbol):
    """只讀快取：Yahoo 有行情用 Yahoo，否則用 FinMind 日線；都沒有回傳空表。"""
    path = CACHE / f"{_safe_name(f'ohlcv_{symbol}_{START}_{END}')}.parquet"
    if path.exists():
        return clean_ohlcv(pd.read_parquet(path))
    found = sorted(CACHE.glob(f"finmind_{symbol}_{START}_*.parquet"))
    if found:
        return pd.read_parquet(found[-1])
    return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], name="date"), dtype=float)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "download"])
    {"build": build, "download": download}[parser.parse_args().action]()
