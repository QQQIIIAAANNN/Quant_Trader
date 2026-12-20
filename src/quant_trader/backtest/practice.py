"""非正式 practice 虛擬帳戶。沒有券商 API，行情取得與 SQLite 交易分開。"""
import json
import logging
import math
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event, Thread

if __package__:
    from .intraday import session
    from .quotes import QuoteFeed, positive
else:
    from intraday import session
    from quotes import QuoteFeed, positive

MARKETS = {"TW": (1_000_000, "0050.TW"), "US": (30_000, "SPY")}
SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (market TEXT PRIMARY KEY, state TEXT NOT NULL, revision INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS journal (market TEXT, stamp INTEGER, kind TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS equity (market TEXT, stamp INTEGER, value REAL, benchmark REAL,
                                   PRIMARY KEY (market, stamp));
"""


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def initial(market):
    cash, symbol = MARKETS[market]
    return dict(market=market, initial=cash, cash=cash, equity=cash, peak=cash, drawdown=0, worst=0,
                benchmark=cash, index=symbol, realized=0, fees=0, positions={}, orders={}, warnings=[],
                mode="pause", started=None, last=None, month=None, locked=False, status="尚未啟動")


def fee(market, value, sell=False):
    if market == "US":
        return value * .0005
    return max(20, value * .001425 * .6) + value * (.004 if sell else .001)


def window(brief, now, state=None):
    calendar = brief.get("sessions") or (state or {}).get("calendar", [])
    return next(((a, b) for a, b in calendar if a <= now < b), None)


def usable(q, now, market, hours):
    if not q or q.get("failed") or not positive(q.get("price")) or not hours:
        return False
    stamp = q["time"]
    if not hours[0] <= stamp <= q["fetched"] <= now < hours[1] or now - stamp >= 120:
        return False
    return session(stamp, market == "TW", q.get("periods"))[1] == "regular"


def valid_plan(state, brief, now):
    return bool(brief and brief["market"] == state["market"] and not brief["errors"]
                and brief["created"] <= now < brief["sessions"][0][1]
                and now - brief["created"] < 4 * 86400
                and (not state.get("strategy") or state["strategy"] == [brief["ranking"], brief["llm"]]))


def plan_orders(state, brief, now, log):
    month = brief["trade_day"][:7]
    if (state["month"] == month or (state["month"] and not brief["month_end"])
            or state["locked"] or state["mode"] != "run" or not valid_plan(state, brief, now)):
        return
    rows = {row["ticker"]: row for row in brief["rows"]}
    picks = brief["picks"]
    if (len(set(picks)) != len(picks) or len(picks) > 8 or any(
            t not in rows or rows[t]["flags"] or (t.endswith((".TW", ".TWO")) != (state["market"] == "TW"))
            or not positive(rows[t].get("reference")) for t in picks)):
        raise ValueError("不合規的候選資料")
    if any(t not in rows or "資料不足" in rows[t]["flags"] for t in state["positions"]):
        state["warnings"].append("持倉研究資料不足，暫緩調倉")
        return
    state["month"] = month
    when = max(brief["created"], state["authorized"])
    for t, lot in state["positions"].items():
        if t not in picks:
            state["orders"].setdefault(t, dict(side="SELL", reason="月調倉", after=when, source=lot["source"]))
    budget = state["equity"] * .125
    for t in picks:
        if t not in state["positions"]:
            state["orders"][t] = dict(side="BUY", reason=brief["ranking"], after=when, budget=budget,
                                      reference=rows[t]["reference"], until=brief["sessions"][0][1])
    log("決策", brief)


def buy(state, symbol, q, order):
    market, price = state["market"], q["price"]
    if len(state["positions"]) >= 8 or state["locked"]:
        return None
    budget = min(order["budget"], state["cash"], state["equity"] * .125)
    shares = math.floor(budget / (price * 1.01))
    value = price * shares
    cost = fee(market, value)
    if not shares or value + cost > budget:
        return None
    state["cash"] -= value + cost
    state["positions"][symbol] = dict(entry=price, mark=price, stamp=q["time"], shares=shares,
                                      paid=value + cost, stop=price * .92, source=q["source"])
    return dict(shares=shares, cost=cost)


def sell(state, symbol, q):
    lot = state["positions"].pop(symbol)
    value = lot["shares"] * q["price"]
    cost = fee(state["market"], value, True)
    pnl = value - cost - lot["paid"]
    state["cash"] += value - cost
    state["realized"] += pnl
    return dict(shares=lot["shares"], cost=cost, pnl=pnl, stop=lot["stop"])


def mark(state):
    state["equity"] = state["cash"] + sum(l["shares"] * l["mark"] for l in state["positions"].values())
    state["peak"] = max(state["peak"], state["equity"])
    state["drawdown"] = state["equity"] / state["peak"] - 1
    state["worst"] = min(state["worst"], state["drawdown"])
    if state["drawdown"] <= -.20:
        state["locked"] = True


def advance(state, brief, quotes, now, log):
    if state["mode"] == "pause":
        return
    state["last"] = now
    state["warnings"] = []
    market, orders = state["market"], state["orders"]
    if brief.get("sessions"):
        state["calendar"] = brief["sessions"]
    hours = window(brief, now, state)
    ready = valid_plan(state, brief, now)
    for t, order in list(orders.items()):
        if order["side"] == "BUY" and (not ready or now >= order["until"] or state["mode"] != "run"
                                       or t not in brief.get("picks", [])):
            log("取消", dict(ticker=t, reason="買單到期或暫停"))
            del orders[t]
        elif order["side"] == "BUY":
            order["after"] = max(order["after"], brief["created"])
        elif order["reason"] == "月調倉" and state["mode"] == "risk":
            log("取消", dict(ticker=t, reason="只做風控"))
            del orders[t]
    if not hours:
        remaining = any(b > now for _, b in state.get("calendar", []))
        state["status"] = "等待一般盤" if remaining else "交易日曆到期，請更新"
        return
    if ready:
        plan_orders(state, brief, now, log)
    elif state["mode"] == "run":
        state["warnings"].append("研究資料缺漏、過期或模式不同，停止建倉")
    symbols = set(orders) | set(state["positions"]) | {state["index"]}
    fresh = {}
    for t in sorted(symbols):
        q = quotes.get(t)
        lot = state["positions"].get(t)
        if (not usable(q, now, market, hours) or q["time"] <= state["authorized"]
                or q["ticker"] != t or (lot and (q["source"] != lot["source"] or q["time"] < lot["stamp"]))):
            state["warnings"].append(t + " 缺同來源新報價")
            continue
        base = lot["mark"] if lot else orders.get(t, {}).get("reference")
        if base and not .6 < q["price"] / base < 1.4:
            state["warnings"].append(t + " 價格斷點，請核對公司行動")
            continue
        fresh[t] = q
        if lot:
            lot.update(mark=q["price"], stamp=q["time"])
            if q["price"] <= lot["stop"] and t not in orders:
                orders[t] = dict(side="SELL", reason="停損", after=now, source=q["source"])
                log("觸價", dict(ticker=t, time=q["time"], price=q["price"], stop=lot["stop"]))
    mark(state)
    index = fresh.get(state["index"])
    if index:
        if "passive" not in state:
            n = math.floor(state["initial"] / (index["price"] * 1.002))
            value = n * index["price"]
            state["passive"] = dict(shares=n, cash=state["initial"]-value-fee(market, value),
                                    source=index["source"], entry=index["price"], start=index["time"])
        base = state["passive"]
        if base["source"] == index["source"]:
            state["benchmark"] = base["cash"] + base["shares"] * index["price"]
            base["stamp"] = index["time"]
        else:
            state["warnings"].append("基準行情來源變更")
    incomplete = any(t not in fresh for t in state["positions"]) or not index
    for t in sorted(list(orders), key=lambda k: orders[k]["side"] == "BUY"):
        order, q = orders[t], fresh.get(t)
        if not q or q["time"] <= order["after"]:
            continue
        if order["side"] == "BUY":
            if (state["mode"] != "run" or incomplete or state["locked"]
                    or any(o["side"] == "SELL" for o in orders.values())):
                continue
            if market == "TW" and q["price"] >= order["reference"] * 1.095:
                continue
            filled = buy(state, t, q, order)
        else:
            if market == "TW" and q.get("previous") and q["price"] <= q["previous"] * .905:
                continue
            filled = sell(state, t, q)
        if filled:
            del orders[t]
            state["fees"] += filled["cost"]
            log(order["side"], dict(**filled, ticker=t, time=q["time"], price=q["price"], source=q["source"],
                                    reason=order["reason"], cash=state["cash"]))
            mark(state)
    if state["locked"]:
        for t, order in list(orders.items()):
            if order["side"] == "BUY":
                del orders[t]
                log("取消", dict(ticker=t, reason="回撤達限"))
    state["status"] = "回撤達 20%，鎖定新倉" if state["locked"] else "一般盤監看中"


class Practice:
    def __init__(self, folder, feed=None):
        self.folder = folder
        self.db = folder / "practice.sqlite"
        self.feed = feed or QuoteFeed()
        self.wakeup = Event()

    def brief(self, market):
        root = self.folder / "data" if (self.folder / "data").is_dir() else self.folder
        file = root / f"brief_{market}.json"
        try:
            return json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def read(self, market):
        if market not in MARKETS:
            raise ValueError("市場錯誤")
        state, revision = initial(market), 0
        result = dict(journal=[], curve=[])
        if self.db.exists():
            with closing(sqlite3.connect(self.db)) as db:
                db.execute("BEGIN")
                row = db.execute("SELECT state,revision FROM accounts WHERE market=?", (market,)).fetchone()
                if row:
                    state, revision = json.loads(row[0]), row[1]
                result["journal"] = [dict(stamp=t, kind=k, data=json.loads(v)) for t, k, v in db.execute(
                    "SELECT stamp,kind,payload FROM journal WHERE market=? ORDER BY rowid DESC LIMIT 100", (market,))]
                result["curve"] = list(reversed(db.execute(
                    "SELECT stamp,value,benchmark FROM equity WHERE market=? ORDER BY stamp DESC LIMIT 600",
                    (market,)).fetchall()))
        now = int(time.time())
        brief = self.brief(market)
        return dict(**result, state=state, revision=revision, brief=brief, now=now,
                    ready=valid_plan(state, brief, now), open=bool(window(brief, now, state)))

    def save(self, state, revision, records, now):
        market = state["market"]
        with closing(sqlite3.connect(self.db)) as db, db:
            db.executescript(SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT revision FROM accounts WHERE market=?", (market,)).fetchone()
            if (row[0] if row else 0) != revision:
                return False
            db.execute("INSERT OR REPLACE INTO accounts VALUES (?,?,?)", (market, encode(state), revision+1))
            db.executemany("INSERT INTO journal VALUES (?,?,?,?)",
                           [(market, now, kind, encode(payload)) for kind, payload in records])
            if state["last"] == now and window({}, now, state):
                db.execute("INSERT OR REPLACE INTO equity VALUES (?,?,?,?)",
                           (market, now, state["equity"], state["benchmark"]))
        return True

    def control(self, market, mode):
        if mode not in ("run", "risk", "pause"):
            raise ValueError("操作錯誤")
        for _ in range(3):
            view = self.read(market)
            s, now = view["state"], view["now"]
            if mode == s["mode"]:
                return
            if mode == "run":
                if not view["ready"] or s["locked"]:
                    raise ValueError("請確認研究日期與策略")
                s["strategy"] = [view["brief"]["ranking"], view["brief"]["llm"]]
            if mode != "pause":
                s["started"] = s["started"] or now
                s["authorized"] = now
            s.update(mode=mode, status="已暫停" if mode == "pause" else "等待更新")
            if self.save(s, view["revision"], [("控制", dict(mode=mode))], now):
                self.wakeup.set()
                return
        raise ValueError("帳戶同步中")

    def tick(self, market):
        view = self.read(market)
        s, brief = view["state"], view["brief"]
        if s["mode"] == "pause":
            return
        quotes = {}
        if view["open"]:
            names = set(s["positions"]) | set(s["orders"]) | {s["index"]}
            if view["ready"] and s["mode"] == "run" and s["month"] != brief["trade_day"][:7]:
                names.update(brief["picks"])
            with ThreadPoolExecutor(max_workers=3) as pool:
                symbols = sorted(names)
                quotes = dict(zip(symbols, pool.map(self.feed.get, symbols)))
        now = int(time.time())
        if brief.get("created") != self.brief(market).get("created"):
            return
        entries = []
        advance(s, brief, quotes, now, lambda k, v: entries.append((k, v)))
        self.save(s, view["revision"], entries, now)

    def start(self):
        def run():
            while True:
                self.wakeup.clear()
                for market in MARKETS:
                    try:
                        self.tick(market)
                    except Exception:
                        logging.exception("虛擬帳戶本輪中止 %s", market)
                self.wakeup.wait(30)
        Thread(target=run, name="practice", daemon=True).start()
