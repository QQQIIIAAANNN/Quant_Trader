"""從既有逐日引擎重播交易，完整批次才替換讀取中的 SQLite 資料庫。"""
import json
import math
import sqlite3
import zlib
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from quant_trader.backtest.allocation import passive_curve
from quant_trader.backtest.dataset import build_dataset, load_raw, snapshot_end
from quant_trader.backtest.engine import Account, first_listed_day, step_day
from quant_trader.backtest.metrics import cagr, max_drawdown, sharpe
from quant_trader.config import CONFIG_DIR, load_profile, load_yaml, market_of, resolve_path, tradable_tickers
from quant_trader.models import Market

DATABASE = resolve_path("data/dashboard.sqlite")
PROFILES = {"broad": "擴大個股", "etf_plus": "多元 ETF", "stocks": "原個股", "etf": "原 ETF"}
SCHEMA = """
CREATE TABLE runs(id TEXT PRIMARY KEY, profile TEXT, label TEXT, market TEXT, benchmark TEXT,
                  start TEXT, end TEXT, size INTEGER, quoted INTEGER, rules TEXT, updated TEXT);
CREATE TABLE daily(run TEXT, day TEXT, equity REAL, benchmark REAL, cash REAL, regime TEXT,
                   holdings TEXT, orders TEXT, PRIMARY KEY(run,day)) WITHOUT ROWID;
CREATE TABLE instruments(run TEXT, ticker TEXT, name TEXT, sector TEXT, first TEXT, last TEXT,
                         PRIMARY KEY(run,ticker)) WITHOUT ROWID;
CREATE TABLE candles(run TEXT, ticker TEXT, bars BLOB, PRIMARY KEY(run,ticker)) WITHOUT ROWID;
CREATE TABLE fills(run TEXT, day TEXT, signal TEXT, ticker TEXT, side TEXT, reason TEXT,
                   shares REAL, price REAL, cost REAL, score REAL, stop REAL, entry TEXT,
                   pnl REAL, net REAL, rotation INTEGER);
CREATE INDEX timeline ON fills(run,day);
CREATE INDEX security ON fills(run,ticker,day);
"""


def parameters(profile):
    settings, universe = load_profile("etf" if profile == "etf_plus" else profile)
    if profile == "etf_plus":
        groups = load_yaml(CONFIG_DIR / "etf_pool.yaml")
        universe["chains"] = {}
        universe["news_queries"] = {}
        settings["supply_chain"]["enabled"] = False  # 原 ETF 產業鏈權重為零
        for sector, members in groups.items():
            if universe["news_queries"].keys() & members.keys():
                raise ValueError("ETF 名單重複")
            universe["news_queries"].update(members)
            universe["chains"][sector] = dict(
                name=sector, leaders=[t for t in members if market_of(t) == Market.US],
                tw_followers=[t for t in members if market_of(t) == Market.TW])
    return settings, universe


def company_names():
    """顯示用名稱不參與歷史選股。"""
    result = dict(load_profile("stocks")[1]["news_queries"])
    files = sorted(resolve_path("data/monitor").glob("????-??-??/stocks.csv"))
    if files:
        for row in pd.read_csv(files[-1], dtype={"Code": str}).itertuples():
            suffix = ".TW" if row.market == "上市" else ".TWO"
            result[row.Code + suffix] = row.Name
    nasdaq = resolve_path("data/broad/nasdaqtraded.txt")
    if nasdaq.is_file():
        table = pd.read_csv(nasdaq, sep="|", keep_default_na=False)
        for symbol, name in zip(table.Symbol, table["Security Name"]):
            result[symbol.replace(".", "-")] = name.split(" Common Stock")[0].split(" - ")[0]
    return result


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def write_symbols(db, run, market, universe, data, days, names):
    count = 0
    sectors = {}
    for group in universe["chains"].values():
        for ticker in group["leaders"] + group["tw_followers"]:
            sectors.setdefault(ticker, group["name"])
    for ticker, sector in sectors.items():
        if market_of(ticker) != market:
            continue
        first = last = None
        if ticker in data.bars:
            bars = data.bars[ticker].loc[days[0]:days[-1]]
            cols = ["open", "high", "low", "close", "volume"]
            if "segment" in bars:
                cols.append("segment")
            rows = bars[cols].dropna(subset=["close"])
            if not rows.empty:
                count += 1
                first, last = (str(rows.index[i].date()) for i in (0, -1))
                text = rows.reset_index().to_json(orient="values", date_format="iso", double_precision=7)
                db.execute("INSERT INTO candles VALUES (?,?,?)", (run, ticker, zlib.compress(text.encode(), 3)))
        db.execute("INSERT INTO instruments VALUES (?,?,?,?,?,?)",
                   (run, ticker, names.get(ticker, ""), sector, first, last))
    return count


def snapshot(account, day, exit_dates):
    holdings = [dict(ticker=p.ticker, shares=p.shares, entry=str(p.entry_date), price=p.entry_price,
                     close=p.last_price, mark=str(p.last_price_day or p.entry_date), stop=p.stop_price,
                     weight=p.market_value/account.equity(), pnl=p.market_value-p.shares*p.entry_price-p.entry_cost)
                for p in account.positions.values()]
    orders = []
    for ticker, reason in account.pending_exits.items():
        orders.append(dict(ticker=ticker, side="SELL", reason=reason.value, signal=exit_dates.setdefault(ticker, day),
                           stop=account.positions[ticker].stop_price))
    for order in account.pending_entries:
        c = order.candidate
        orders.append(dict(ticker=c.ticker, side="BUY", reason=c.setup.value, signal=day, score=c.score))
    return holdings, orders


def replay(db, run, data, settings, days, reference, initial):
    account = Account(data.market, initial)
    exits = {}
    for stamp in days:
        day = str(stamp.date())
        planned = {o.candidate.ticker: o.candidate.score for o in account.pending_entries}
        prior = {t: p.stop_price for t, p in account.positions.items()}
        signal = str(account.last_day)
        filled = step_day(account, data, stamp, settings)
        rotation = len({f.side for f in filled}) == 2
        sales = {t.ticker: t for t in account.trades if t.exit_date == stamp.date()} if filled else {}
        for f in filled:
            t = sales.get(f.ticker)
            stop = prior[f.ticker] if t else account.positions[f.ticker].initial_stop
            db.execute("INSERT INTO fills VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                run, day, exits.pop(f.ticker) if t else signal, f.ticker, f.side.value, f.reason,
                f.shares, f.price, f.cost, planned.get(f.ticker), stop, str(t.entry_date) if t else day,
                t.pnl if t else None, t.pnl/(t.entry_price*t.shares) if t else None, rotation))
        holdings, orders = snapshot(account, day, exits)
        if filled or stamp == days[-1]:
            pnl = sum(t.pnl for t in account.trades) + sum(p["pnl"] for p in holdings)
            if account.cash < 0 or not math.isclose(initial + pnl, account.equity(), abs_tol=1e-5):
                raise ValueError(f"{run} {day} 持倉、現金與損益不一致")
        db.execute("INSERT INTO daily VALUES (?,?,?,?,?,?,?,?)",
                   (run, day, account.equity(), reference.at[stamp], account.cash, data.regime.at[stamp].value,
                    encode(holdings), encode(orders)))
    return account


def write_profile(db, profile, names, updated):
    settings, universe = parameters(profile)
    start, end = map(pd.Timestamp, settings["backtest"]["out_of_sample"])
    raw = load_raw(settings, universe, snapshot_end(settings))
    for market, data in build_dataset(raw, settings, universe).items():
        key = market.value.lower()
        run = profile + "_" + market.value
        benchmark = settings["backtest"]["benchmarks"][market.value]
        initial = settings["capital"][key]["initial"]
        days = data.calendar[(data.calendar >= max(start, first_listed_day(data))) & (data.calendar <= end)]
        prices = raw.bars[benchmark].reindex(days)
        reference = passive_curve(prices, market, initial, 1., settings["costs"][key])
        listed = [t for t in tradable_tickers(universe) if market_of(t) == market]
        if profile != "broad" and any(data.bars[t].close.last_valid_index() != days[-1] for t in listed):
            raise ValueError(f"{run} 期末行情不完整")
        quoted = write_symbols(db, run, market, universe, data, days, names | universe.get("news_queries", {}))
        rules = {k: settings[k] for k in ("technical", "risk", "scoring", "regime")}
        db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                   (run, profile, PROFILES[profile], market.value, benchmark, str(days[0].date()),
                    str(days[-1].date()), len(listed), quoted, encode(rules), updated))
        account = replay(db, run, data, settings, days, reference, initial)
        curve = account.equity_curve()
        print(run, len(listed), quoted, len(account.trades), f"年化 {cagr(curve):.2%} 基準 {cagr(reference):.2%}",
              f"回撤 {max_drawdown(curve):.2%} 基準 {max_drawdown(reference):.2%} Sharpe {sharpe(curve):.3f}", flush=True)


def rebuild(path=DATABASE):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    updated = datetime.now(timezone.utc).isoformat()
    names = company_names()
    with NamedTemporaryFile(dir=path.parent, suffix=".sqlite", delete=False) as tmp:
        staged = Path(tmp.name)
    with closing(sqlite3.connect(staged)) as db, db:
        db.executescript(SCHEMA)
        for profile in ("etf", "etf_plus", "stocks", "broad"):
            print("正在建立", profile, flush=True)
            write_profile(db, profile, names, updated)
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("交易資料庫未通過檢查")
    staged.replace(path)
    print(path)


if __name__ == "__main__":
    rebuild()
