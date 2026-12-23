"""寬股票池：台股全部上市櫃普通股（含 2004 年後下市）、美股市值 10 億美元以上普通股。

每月再依當時成交值取前 N 檔，降低「只用今日大型股回測」的存活者偏差。
下市台股以 FinMind 未還原日線補上，單日漲跌超過 11% 視為公司行動不計報酬。
"""

import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd
import requests
import yaml

from quant_trader.backtest.periods import END
from quant_trader.config import CONFIG_DIR, resolve_path
from quant_trader.data.chips import FINMIND_URL, _auth_headers
from quant_trader.data.market import COLUMNS, _fetch_cached

PATH = CONFIG_DIR / "universe_wide.yaml"
START = date(2003, 1, 1)
EXCLUDED = re.compile(r"ETF|ETN|存託|受益|指數|Index|所有證券")
NOT_COMMON = re.compile(r"ETF|Fund|Trust|Notes|Bond|Warrant|Right|Unit|Preferred|Depositary Share", re.I)
LIMIT_MOVE = 0.11  # 台股漲跌幅上限 10%（2015 年前 7%）


def finmind(dataset, **params):
    r = requests.get(FINMIND_URL, params=dict(dataset=dataset, **params), headers=_auth_headers(), timeout=60)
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
        & us.stock_id.str.fullmatch(r"[A-Z]+(\.[A-Z])?")
    ]
    tickers = sorted(us.stock_id.str.replace(".", "-", regex=False).unique())
    data = dict(
        retrieved=str(date.today()),
        sources=dict(TW="FinMind TaiwanStockInfo、TaiwanStockDelisting", US="FinMind USStockInfo，市值 ≥ 10 億美元"),
        TW=dict(listed=listed, delisted=delisted),
        US=dict(listed=tickers),
    )
    PATH.write_text(yaml.safe_dump(data, allow_unicode=True, width=120), encoding="utf-8")
    return data


def industries(market):
    """目前的產業分類（下市股沒有分類）。快取在 data/cache/industry_{market}.csv。"""
    path = resolve_path(f"data/cache/industry_{market}.csv")
    if not path.exists():
        if market == "TW":
            info = finmind("TaiwanStockInfo")
            suffix = {"twse": ".TW", "tpex": ".TWO"}
            info = info[info.type.isin(suffix)]
            table = pd.DataFrame({"symbol": info.stock_id + info.type.map(suffix), "industry": info.industry_category})
        else:
            info = finmind("USStockInfo")
            symbols = info.stock_id.str.replace(".", "-", regex=False)
            table = pd.DataFrame({"symbol": symbols, "industry": info.Subsector})
        table.drop_duplicates("symbol").to_csv(path, index=False)
    return pd.read_csv(path).set_index("symbol").industry


def delisted_bars(symbol, until, cache):
    path = cache / f"finmind_{symbol}_{START}_{until}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    raw = finmind("TaiwanStockPrice", data_id=symbol.split(".")[0], start_date=str(START), end_date=str(until))
    if raw.empty:
        frame = pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], name="date"), dtype=float)
    else:
        raw = raw[raw.close > 0]
        frame = pd.DataFrame(
            dict(open=raw.open, high=raw["max"], low=raw["min"], close=raw.close, volume=raw.Trading_Volume),
            index=pd.DatetimeIndex(pd.to_datetime(raw.date), name="date"),
        ).astype(float)
        frame = neutralize_actions(frame)
    frame.to_parquet(path)
    return frame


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


def load():
    return yaml.safe_load(PATH.read_text(encoding="utf-8"))


def yahoo(name, cache):
    """Yahoo 限流時等待重試；查無行情的空表不快取。"""
    from yfinance.exceptions import YFRateLimitError

    while True:
        try:
            return len(_fetch_cached(name, START, END, cache))
        except YFRateLimitError:
            time.sleep(120)


def download():
    data = load() if PATH.exists() else build()
    cache = resolve_path("data/cache")
    names = data["TW"]["listed"] + data["US"]["listed"]
    with ThreadPoolExecutor(3) as pool:
        sizes = dict(zip(names, pool.map(lambda n: yahoo(n, cache), names)))
    print("Yahoo", len(names), "檔，無資料", sum(s == 0 for s in sizes.values()), flush=True)
    # Yahoo 已無行情的台股（多為近年下市或合併）改用 FinMind 未還原日線
    missing = {s: str(END) for s in data["TW"]["listed"] if not sizes[s]}
    for symbol, day in (data["TW"]["delisted"] | missing).items():
        while True:
            try:
                delisted_bars(symbol, min(pd.Timestamp(day).date(), END), cache)
                break
            except requests.HTTPError as e:
                if e.response.status_code not in (402, 429):
                    raise
                print("FinMind 額度用完，等待", time.strftime("%H:%M"), flush=True)
                time.sleep(600)
    print("下市台股", len(data["TW"]["delisted"]), "檔", flush=True)


def bars_for(symbol):
    """只讀快取：Yahoo 有行情用 Yahoo，否則用 FinMind 下市日線；都沒有回傳空表。"""
    from quant_trader.data.market import clean_ohlcv
    from quant_trader.data.store import _safe_name

    cache = resolve_path("data/cache")
    yahoo_path = cache / f"{_safe_name(f'ohlcv_{symbol}_{START}_{END}')}.parquet"
    if yahoo_path.exists():
        return clean_ohlcv(pd.read_parquet(yahoo_path))
    found = sorted(cache.glob(f"finmind_{symbol}_{START}_*.parquet"))
    if found:
        return pd.read_parquet(found[-1])
    return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], name="date"), dtype=float)


def symbols(market):
    data = load()[market]
    return data["listed"] + list(data.get("delisted", {}))


def write_rank_pool(months=24, spare=2):
    """月選股模擬盤的候選池：近 months 個月底曾排進成交值前 spare×POOL 名的股票及其產業別。

    模擬盤每月只需下載這份名單，不必掃全市場；每年重建一次即可。
    """
    from quant_trader.strategy.ranking import POOL, eligible
    from research.factors import load_prices, month_ends

    data = {}
    for market in ("TW", "US"):
        p = load_prices(market, "wide")
        mask = eligible(p["close"], p["volume"], spare * POOL[market])
        recent = mask.loc[month_ends(p["close"].index)[-months:]].any()
        groups = industries(market)
        data[market] = {s: (None if pd.isna(groups.get(s)) else groups.get(s)) for s in sorted(recent[recent].index)}
    data = dict(as_of=str(END), months=months, spare=spare) | data
    path = CONFIG_DIR / "universe_rank.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, width=120), encoding="utf-8")
    return {m: len(data[m]) for m in ("TW", "US")}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "download", "pool"])
    action = parser.parse_args().action
    print({"build": build, "download": download, "pool": write_rank_pool}[action]())
