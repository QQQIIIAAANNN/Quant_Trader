"""月選股模擬盤：每月最後一個交易日收盤選股，次一交易日收盤等權換股。

規則與回測（research/factors.py）相同：候選池每月依成交值取前段，指標排名取前 N 檔。
帳戶逐日存成 JSON；還原價因除權息改變時，以股數吸收差額，等同含息報酬。
"""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from math import floor, isclose, isfinite

import pandas as pd
import requests

from quant_trader.backtest.costs import trade_cost
from quant_trader.config import CONFIG_DIR, is_etf, load_yaml
from quant_trader.data import fundamentals
from quant_trader.data.market import fetch_many
from quant_trader.models import SESSION_CLOSE, Market, Side
from quant_trader.signals.prices import PRICE_TOLERANCE
from quant_trader.strategy import ranking

BENCHMARK = {"TW": "0050.TW", "US": "SPY"}
LOOKBACK = timedelta(days=420)  # 12-1 月動能與一年行情門檻所需
MAX_MISSING = 0.1  # 缺漏超過一成就停止，避免用殘缺資料選出另一種策略
REFRESH = {"MonthRevenue", "FinancialStatements", "PER"}  # 台股選股日重抓的 FinMind 資料


# ---------- 行情 ----------


def sessions(market, start, end):
    import exchange_calendars as xc

    exchange = xc.get_calendar("XTAI" if market == "TW" else "XNYS")
    return pd.DatetimeIndex(exchange.sessions_in_range(start, end)).tz_localize(None)


def closed_sessions(market, now, start):
    zone, close = SESSION_CLOSE[Market(market)]
    local = now.astimezone(zone)
    last = local.date() if local.time() >= close else local.date() - timedelta(days=1)
    return sessions(market, pd.Timestamp(start), pd.Timestamp(last))


def is_month_end(day, market):
    following = sessions(market, day + timedelta(days=1), day + timedelta(days=10))
    return len(following) > 0 and following[0].month != day.month


def load_bars(symbols, start, end):
    def one(symbol):
        return fetch_many([symbol], start, end, None)

    with ThreadPoolExecutor(4) as pool:
        return {k: v for batch in pool.map(one, sorted(set(symbols))) for k, v in batch.items()}


def panel(bars, calendar, field):
    frame = pd.DataFrame({s: b[field] for s, b in bars.items() if len(b)})
    return frame.reindex(calendar).ffill(limit=20)


def ready_days(days, benchmark):
    """從頭連續有基準收盤價的日子；行情來源常晚幾小時才補齊收盤價，缺價日留到下次處理。"""
    return days[(benchmark.reindex(days) > 0).cummin().to_numpy()]


# ---------- 選股 ----------


def update_fundamentals(symbols, kinds, force):
    """重抓台股基本面；force 為假時只補沒有檔案的股票。失敗超過一成即停止。"""
    failed = []
    for symbol in symbols:
        for kind in kinds:
            if not force and (fundamentals.ROOT / "TW" / symbol / f"{kind}.parquet").exists():
                continue
            try:
                fundamentals.refresh("TW", symbol, kind)
            except (requests.RequestException, ValueError) as error:
                failed.append(symbol)
                if len(failed) > MAX_MISSING * len(symbols):
                    raise ValueError(f"台股 {kind} 更新失敗超過一成，停止選股：{type(error).__name__}") from error
    if failed:
        print("基本面更新失敗", failed)


def select(market, cfg, day, pool):
    """以 day 收盤及之前已知的資料選股，回傳等權持有的代號清單。"""
    calendar = sessions(market, day - LOOKBACK, day)
    bars = load_bars(list(pool), (day - LOOKBACK).date(), day.date() + timedelta(days=1))
    close, volume = panel(bars, calendar, "close"), panel(bars, calendar, "volume")
    priced = sum(day in b.index and b["close"][day] > 0 for b in bars.values())
    if priced < (1 - MAX_MISSING) * len(pool):
        raise ValueError(f"{market} {day.date()} 只取得 {priced}/{len(pool)} 檔股價，停止選股")
    mask = ranking.eligible(close, volume, ranking.POOL[market])
    names = cfg["indicators"][market]
    kinds = {ranking.FUNDAMENTAL[n][0] for n in names if n in ranking.FUNDAMENTAL} & REFRESH
    if market == "TW" and kinds:
        update_fundamentals(list(mask.columns[mask.loc[day]]), kinds, cfg.get("refresh", True))
    zone, closing = SESSION_CLOSE[Market(market)]
    as_of = pd.Timestamp.combine(day.date(), closing).tz_localize(zone)
    industries = pd.Series(pool, dtype=object)
    score = ranking.score(names, market, close, volume, mask, as_of, industries)
    return ranking.pick(score, mask, day, cfg["top"])


# ---------- 帳戶 ----------


def new_account(cfg, market):
    cash = float(cfg["capital"][market.lower()])
    return dict(cash=cash, holdings={}, pending=None, history=[], fills=[], benchmark=None)


def rebase(holding, closes):
    """還原價改變（除權息）時調整股數，使市值不變。"""
    price = closes[holding["symbol"]].get(pd.Timestamp(holding["mark_date"]))
    if price is None or not isfinite(price) or price <= 0:
        raise ValueError(f"無法核對 {holding['symbol']} {holding['mark_date']} 還原價")
    ratio = price / holding["mark"]
    if not isclose(ratio, 1.0, rel_tol=PRICE_TOLERANCE):
        holding["shares"] /= ratio
        holding["mark"] = price


def mark(holding, closes, day):
    price = closes[holding["symbol"]].get(day)
    if price is not None and isfinite(price) and price > 0:
        holding.update(mark=float(price), mark_date=str(day.date()))
    return holding["shares"] * holding["mark"]


def equity(account):
    return account["cash"] + sum(h["shares"] * h["mark"] for h in account["holdings"].values())


def rebalance(account, targets, closes, day, market, costs):
    """先賣後買：每檔目標市值為總淨值除以檔數；當日無價者不交易。"""
    m = Market(market)
    prices = {s: closes[s].get(day) for s in set(targets) | set(account["holdings"])}
    tradable = {s: p for s, p in prices.items() if p is not None and isfinite(p) and p > 0}
    target_value = equity(account) / len(targets) if targets else 0.0
    wanted = {s: floor(target_value / tradable[s]) for s in targets if s in tradable}

    def trade(symbol, side, shares):
        price = tradable[symbol]
        cost = trade_cost(m, side, price, shares, costs, is_etf(symbol))
        account["cash"] += (-1 if side is Side.BUY else 1) * shares * price - cost
        account["fills"].append(
            dict(day=str(day.date()), symbol=symbol, side=side.value, price=price, shares=shares, cost=cost)
        )

    for symbol, h in list(account["holdings"].items()):
        if symbol not in tradable:
            continue
        excess = h["shares"] - wanted.get(symbol, 0)
        if excess > 0:
            trade(symbol, Side.SELL, excess)
            h["shares"] -= excess
            if h["shares"] <= 0:
                del account["holdings"][symbol]
    for symbol, shares in sorted(wanted.items()):
        held = account["holdings"].get(symbol, {}).get("shares", 0)
        price = tradable[symbol]
        buy = shares - held
        while buy > 0 and buy * price + trade_cost(m, Side.BUY, price, buy, costs) > account["cash"]:
            buy -= 1
        if buy > 0:
            trade(symbol, Side.BUY, buy)
            h = account["holdings"].setdefault(symbol, dict(symbol=symbol, shares=0))
            h.update(shares=h["shares"] + buy, mark=price, mark_date=str(day.date()))


def advance(account, cfg, market, days, closes, choose):
    """依序處理新收盤日：執行待換股、逐日評價、月底選股。choose(day) 回傳持股清單。"""
    costs = cfg["costs"][market.lower()]
    bench = BENCHMARK[market]
    for day in days:
        for h in account["holdings"].values():
            mark(h, closes, day)
        if account["pending"] and day > pd.Timestamp(account["pending"]["signal"]):
            rebalance(account, account["pending"]["symbols"], closes, day, market, costs)
            account["pending"] = None
        if account["benchmark"] is None:
            account["benchmark"] = dict(symbol=bench, shares=equity(account) / closes[bench].loc[day], mark=0.0)
        value = mark(account["benchmark"], closes, day)
        account["history"].append(dict(day=str(day.date()), equity=float(equity(account)), benchmark=float(value)))
        if is_month_end(day, market):
            account["pending"] = dict(signal=str(day.date()), symbols=choose(day))
    return account


def run(market, cfg, now, path):
    pool = load_yaml(CONFIG_DIR / "universe_rank.yaml")[market]
    account = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if account is None:
        start = pd.Timestamp(cfg["effective"])
        days = closed_sessions(market, now, start - timedelta(days=40))
        if not len(days[days >= start]):
            print(market, "尚未到啟用日", cfg["effective"])
            return None
        # 新帳戶：以最近一個月底的訊號，在第一個處理日收盤建倉
        account = new_account(cfg, market)
        ends = [d for d in days if d < start and is_month_end(d, market)]
        if ends:
            account["pending"] = dict(signal=str(ends[-1].date()), symbols=select(market, cfg, ends[-1], pool))
        days = days[days >= start][-1:]
    else:
        last = pd.Timestamp(account["history"][-1]["day"])
        days = closed_sessions(market, now, last)
        days = days[days > last]
    if not len(days):
        print(market, "無新增收盤日")
        return account
    held = {h["symbol"] for h in account["holdings"].values()} | {BENCHMARK[market]}
    held |= set((account["pending"] or {}).get("symbols", []))
    first = min([days[0], *(pd.Timestamp(h["mark_date"]) for h in account["holdings"].values() if "mark_date" in h)])
    bars = load_bars(held, (first - timedelta(days=10)).date(), days[-1].date() + timedelta(days=1))
    closes = {s: b["close"] for s, b in bars.items()}
    for h in [*account["holdings"].values(), *([account["benchmark"]] if account["benchmark"] else [])]:
        if "mark_date" in h:
            rebase(h, closes)
    missing = [s for s in held if closes.get(s) is None or closes[s].empty]
    if missing:
        raise ValueError(f"{market} 缺少行情 {missing}")
    waiting = days[0].date()
    days = ready_days(days, closes[BENCHMARK[market]])
    if not len(days):
        raise ValueError(f"{BENCHMARK[market]} 尚無 {waiting} 收盤價")

    def choose(day):
        picks = select(market, cfg, day, pool)
        bars.update(load_bars(set(picks) - set(bars), day.date(), days[-1].date() + timedelta(days=1)))
        closes.update({s: bars[s]["close"] for s in picks})
        return picks

    advance(account, cfg, market, days, closes, choose)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(account, allow_nan=False, ensure_ascii=False, indent=1), encoding="utf-8")
    temp.replace(path)
    last = account["history"][-1]
    print(market, last, "持股", sorted(account["holdings"]), "待換股", account["pending"])
    return account


def main():
    import argparse
    from datetime import datetime, timezone
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from quant_trader.config import resolve_path

    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="用暫存空帳戶試跑，不寫正式帳戶")
    args = parser.parse_args()
    cfg = load_yaml(CONFIG_DIR / "settings_rank.yaml")
    cfg["costs"] = load_yaml(CONFIG_DIR / "settings.yaml")["costs"]
    cfg["refresh"] = not args.check  # 試跑只補缺少的基本面
    now = datetime.now(timezone.utc)
    with TemporaryDirectory() as temp:
        folder = Path(temp) if args.check else resolve_path(f"data/paper/rank/v{cfg['version']}")
        failed = False
        for market in cfg["indicators"]:
            try:
                run(market, cfg, now, folder / f"{market}.json")
            except (ValueError, requests.RequestException) as error:
                failed = True
                print(market, "未更新，下次執行會重試：", error)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
