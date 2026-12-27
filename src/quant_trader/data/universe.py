"""股票池：台股全部上市櫃普通股（含 2004 年後下市）、美股市值 10 億美元以上普通股。

    python -m quant_trader.data.universe   # 重建股票清單 config/universe_wide.yaml

下市台股以 FinMind 未還原日線補上，單日漲跌超過 11% 視為公司行動不計報酬。
"""

import os
import re
import time
from datetime import date

import pandas as pd
import requests
import yaml
from yfinance.exceptions import YFRateLimitError

from quant_trader.config import CONFIG_DIR, FORECAST, load_yaml, resolve_path
from quant_trader.data.market import COLUMNS, clean_ohlcv
from quant_trader.data.store import _safe_name

PATH = CONFIG_DIR / "universe_wide.yaml"
CACHE = resolve_path("data/cache")
START, END = FORECAST["history"], FORECAST["end"]
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
EXCLUDED = re.compile(r"ETF|ETN|存託|受益|指數|Index|所有證券")
NOT_COMMON = re.compile(r"\b(ETF|Fund|Trust|Notes|Bonds?|Warrants?|Rights?|Units?|Preferred|Depositary Shares?)\b", re.I)
LIMIT_MOVE = 0.11  # 台股漲跌幅上限 10%（2015 年前 7%）
WAITS = {402: 600, 429: 600, 307: 40}  # FinMind 額度用完、證交所隨機拒絕時，隔幾秒重試


def finmind(dataset, **params):
    token = os.environ.get("FINMIND_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    r = requests.get(FINMIND_URL, params=dict(dataset=dataset, **params), headers=headers, timeout=60)
    r.raise_for_status()
    return pd.DataFrame(r.json()["data"])


def build():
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
        & us.stock_id.str.fullmatch(r"[A-Z]+([./][A-Z])?")
    ]
    data = dict(
        retrieved=str(date.today()),
        sources=dict(TW="FinMind TaiwanStockInfo、TaiwanStockDelisting", US="FinMind USStockInfo，市值 ≥ 10 億美元"),
        TW=dict(listed=listed, delisted=delisted),
        US=dict(listed=sorted(us.stock_id.str.replace("[./]", "-", regex=True).unique())),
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


def finmind_files(symbol):
    return sorted(CACHE.glob(f"finmind_{symbol}_{START}_*.parquet"))


def stopped(path):
    """這份日線結束前一個月就沒有成交，代表已停止交易。"""
    end = pd.Timestamp(path.stem.rsplit("_", 1)[1])
    return not pd.read_parquet(path).index.max() > end - pd.Timedelta(days=30)


def fetch_delisted(symbol, until):
    """已停止交易的股票只抓一次。"""
    path, saved = CACHE / f"finmind_{symbol}_{START}_{until}.parquet", finmind_files(symbol)
    if path in saved or (saved and stopped(saved[-1])):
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
            wait = WAITS.get(e.response.status_code)
            if wait is None:
                raise
            print(f"來源暫時不提供（{e.response.status_code}），{wait} 秒後重試", time.strftime("%H:%M"), flush=True)
            time.sleep(wait)


def bars_for(symbol):
    """只讀快取：Yahoo 有行情用 Yahoo，否則用 FinMind 日線；都沒有回傳空表。"""
    path = CACHE / f"{_safe_name(f'ohlcv_{symbol}_{START}_{END}')}.parquet"
    if path.exists():
        return clean_ohlcv(pd.read_parquet(path))
    found = finmind_files(symbol)
    if found:
        return pd.read_parquet(found[-1])
    return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], name="date"), dtype=float)


if __name__ == "__main__":
    build()
