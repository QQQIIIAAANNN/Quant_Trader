"""收盤形成委託，次一交易日開盤先賣後買。帳戶可以直接存成 JSON。"""

from collections import defaultdict
from dataclasses import dataclass
from math import floor, isfinite

import pandas as pd

from quant_trader.backtest.costs import trade_cost
from quant_trader.backtest.metrics import performance
from quant_trader.config import is_etf
from quant_trader.models import SESSION_CLOSE, Market, Side
from quant_trader.portfolio import limits, room
from quant_trader.signals.prices import above

COLUMNS = (
    "date market symbol sleeve action conviction horizon_days thesis invalidation source_ids as_of".split()
)


@dataclass
class Result:
    equity: pd.Series
    exposure: pd.Series
    fills: list
    positions: dict
    metrics: dict
    benchmark: pd.Series | None
    benchmark_metrics: dict


def close_time(day, market):
    zone, t = SESSION_CLOSE[market]
    return pd.Timestamp.combine(day.date(), t).tz_localize(zone)


def group_signals(frame, cfg):
    result = defaultdict(list)
    market = Market(cfg["market"])
    if frame.empty:
        return result
    calendar = cfg["calendar"]
    zones = SESSION_CLOSE[market][0]
    opens = calendar.tz_localize(zones) + pd.Timedelta(hours=9, minutes=30 if market == Market.US else 0)
    times = pd.to_datetime(frame.as_of)
    if times.dt.tz is None:
        times = times.dt.tz_localize(zones)
    days = pd.to_datetime(frame.date)
    indices = calendar.get_indexer(days)
    if (indices < 0).any() or times.isna().any():
        raise ValueError("非交易日或缺 as_of")
    cutoff = opens.append(pd.DatetimeIndex([opens[-1] + pd.Timedelta(days=1)]))
    if (times >= cutoff[indices + 1]).any():
        raise ValueError("as_of 不得晚於或等於次日開盤")
    if (
        not frame.market.eq(market.value).all()
        or not frame.symbol.isin(cfg["bars"]).all()
        or not frame.action.isin(["hold", "enter", "exit"]).all()
        or not frame.conviction.between(0, 1).all()
        or not (frame.horizon_days > 0).all()
        or frame.duplicated(["date", "symbol", "sleeve"]).any()
    ):
        raise ValueError("候選格式、市場或重複訊號錯誤")
    for row in frame[COLUMNS].assign(date=days).itertuples(index=False):
        result[row.date].append(row)
    return result


def new_account(cfg):
    initial = cfg["capital"][cfg["market"].lower()]["initial"]
    return dict(cash=initial, peak=initial, positions={}, pending=[], fills=[], history=[], budgets={})


def key(row):
    return row["sleeve"] + "/" + row["symbol"]


def execute(account, cfg, day):
    market = Market(cfg["market"])
    params = cfg["costs"][market.value.lower()]
    lots = account["positions"]
    pending = account["pending"]
    account["pending"] = []
    for p in lots.values():
        price = cfg["bars"][p["symbol"]].at[day, "open"]
        if 0 < price < float("inf"):
            p["mark"] = float(price)
    for order in pending:
        ticker = order["symbol"]
        name = key(order)
        side = Side(order["side"])
        price = float(cfg["bars"][ticker].at[day, "open"])
        if not 0 < price < float("inf"):
            if side == Side.SELL:
                account["pending"].append(order)
            continue

        def cost(n):
            return trade_cost(market, side, price, n, params, is_etf(ticker))

        pnl = None
        if side == Side.SELL:
            p = lots[name]
            shares = p["shares"] * order["fraction"]
            net = shares * price - cost(shares)
            account["cash"] += net
            pnl = net - p["paid"] * order["fraction"]
            if order["fraction"] == 1:
                del lots[name]
            else:
                p["shares"] -= shares
                p["paid"] *= 1 - order["fraction"]
        else:
            if (
                name in lots
                or sum(p["sleeve"] == order["sleeve"] for p in lots.values())
                >= cfg["portfolio"]["max_positions"]
            ):
                continue
            equity = account["cash"] + sum(p["shares"] * p["mark"] for p in lots.values())
            space = room(
                ticker,
                order["sleeve"],
                cfg["sectors"],
                cfg["portfolio"],
                account["budgets"],
                equity,
                lots.values(),
            )
            budget = min(account["cash"], space, order["target"] * equity)
            if order.get("reduced"):
                budget *= 0.5
            shares = floor(budget / price)
            while shares > 0 and shares * price + cost(shares) > budget:
                shares -= max(1, int((shares * price + cost(shares) - budget) / price))
            if not shares:
                continue
            paid = shares * price + cost(shares)
            account["cash"] -= paid
            stop = price - cfg["risk"]["initial_stop_atr"] * order["atr"]
            lots[name] = dict(
                order,
                shares=shares,
                paid=paid,
                mark=price,
                high=price,
                stop=stop,
                age=0,
                entry=str(day.date()),
            )
        account["fills"].append(
            dict(
                day=str(day.date()),
                symbol=ticker,
                sleeve=order["sleeve"],
                side=side.value,
                price=price,
                shares=shares,
                cost=cost(shares),
                reason=order["reason"],
                pnl=pnl,
            )
        )


def recent_peak(account, portfolio):
    """回撤從近 peak_window 個交易日的最高淨值起算；清倉後高點會隨時間退出視窗，煞車得以解除。"""
    window = portfolio.get("peak_window")
    if not window:
        return account["peak"]
    return max(h["equity"] for h in account["history"][-int(window):])


def step_day(account, cfg, day, signals, reviews=None):
    """正式模擬盤與策略研究共用的單日流程。"""
    reviews = reviews or {}
    execute(account, cfg, day)
    positions = account["positions"]
    portfolio = cfg["portfolio"]
    regime = cfg["regimes"].at[day]
    macro = cfg["regime"]["exposure_cap"][regime]
    exits = {}
    for name, p in positions.items():
        p["age"] += 1
        if (
            p["invalidation"] not in ("atr_stop", "rotation", "value_review")
            and p["age"] >= p["horizon_days"]
        ):
            exits[name] = "horizon"
        if p["sleeve"] == "V" and day >= pd.Timestamp(p["entry"]) + pd.DateOffset(months=12):
            exits[name] = "twelve_months"
        if p.get("deferred") and day >= pd.Timestamp(p["entry"]) + pd.DateOffset(months=3):
            exits.setdefault(name, p["deferred"])
        bars = cfg["bars"][p["symbol"]]
        price = float(bars.at[day, "close"])
        if not isfinite(price):
            continue
        p.update(mark=price, mark_date=str(day.date()))
        if p["invalidation"] == "atr_stop":
            if not above(price, p["stop"]):
                exits[name] = "atr_stop"
            p["high"] = max(price, p["high"])
            multiple = cfg["risk"][
                "trailing_stop_atr_risk_off" if regime == "RISK_OFF" else "trailing_stop_atr"
            ]
            p["stop"] = max(p["stop"], p["high"] - multiple * float(bars.at[day, "atr"]))
    invested = sum(p["mark"] * p["shares"] for p in positions.values())
    equity = account["cash"] + invested
    account["peak"] = max(account["peak"], equity)
    account["history"].append(dict(day=str(day.date()), equity=equity, exposure=invested / equity))
    budgets, scale, halt = limits(portfolio, cfg["sleeves"], macro, 1 - equity / recent_peak(account, portfolio))
    account["budgets"] = budgets
    for row in signals:
        if row.action == "exit":
            name = key(row._asdict())
            p = positions.get(name)
            if row.sleeve == "V" and p and day < pd.Timestamp(p["entry"]) + pd.DateOffset(months=3):
                p["deferred"] = row.invalidation
            else:
                exits[name] = row.invalidation
    waiting = {key(o) for o in account["pending"]}
    kept = []
    for name, p in positions.items():
        if name in waiting:
            continue
        value = p["mark"] * p["shares"]
        amount = (
            0
            if name in exits
            else min(value, room(p["symbol"], p["sleeve"], cfg["sectors"], portfolio, budgets, equity, kept))
        )
        reduce = reviews.get(name) == "reduce"
        if reduce and not p.get("reduced"):
            amount *= 0.5
        p["reduced"] = reduce
        if amount == 0 or value - amount >= p["mark"] or (reduce and amount < value):
            account["pending"].append(
                dict(
                    symbol=p["symbol"],
                    sleeve=p["sleeve"],
                    side="SELL",
                    reason=exits.get(name, "cap"),
                    fraction=1 if not amount else 1 - floor(amount / p["mark"]) / p["shares"],
                )
            )
        if amount:
            kept.append(dict(p, shares=amount / p["mark"]))
    if halt or regime == "RISK_OFF" or not macro:
        return
    for row in sorted(signals, key=lambda r: (r.sleeve, -r.conviction, r.symbol)):
        name = key(row._asdict())
        if row.action != "enter" or name in positions or reviews.get(name) == "veto":
            continue
        bars = cfg["bars"][row.symbol]
        atr = float(bars.at[day, "atr"])
        mark = float(bars.at[day, "close"])
        if not (0 < atr < float("inf") and 0 < mark < float("inf")):
            continue
        target = portfolio["target_atr"] * mark / atr * budgets[row.sleeve] / macro
        if portfolio.get("shared_budget"):
            target = portfolio["target_atr"] * mark / atr * scale
        if portfolio.get("equal_size"):
            target = budgets[row.sleeve] / macro / portfolio["max_positions"]
        account["pending"].append(
            dict(
                symbol=row.symbol,
                sleeve=row.sleeve,
                side="BUY",
                target=target,
                reason=row.thesis,
                reduced=reviews.get(name) == "reduce",
                atr=atr,
                reference=mark,
                horizon_days=int(row.horizon_days),
                invalidation=row.invalidation,
                source_ids=list(row.source_ids),
            )
        )


def benchmark(cfg, days, initial):
    bars = cfg["benchmark"].reindex(days)
    valid = bars[(bars.open > 0) & (bars.volume > 0)]
    if valid.empty:
        return None, {}
    price = valid.open.iloc[0]
    market = Market(cfg["market"])
    shares = int(initial / price)
    fee = 0.0
    while shares:
        fee = trade_cost(market, Side.BUY, price, shares, cfg["costs"][market.value.lower()], True)
        if shares * price + fee <= initial:
            break
        shares -= 1
    if not shares:
        return None, {}
    invested = (bars.close.ffill() * shares).where(days >= valid.index[0], 0.0)
    equity = (invested + initial - shares * price - fee).where(days >= valid.index[0], initial)
    curve = pd.DataFrame(dict(equity=equity, exposure=invested / equity))
    return equity, performance(curve, [dict(side="BUY", price=price, shares=shares)], initial)


def simulate(groups, cfg):
    days = cfg["calendar"]
    start, end = cfg["period"]
    days = days[(days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))]
    account = new_account(cfg)
    initial = account["cash"]
    for day in days:
        step_day(account, cfg, day, groups.get(day, ()), cfg.get("reviews", {}).get(day))
    curve = pd.DataFrame(account["history"])
    curve.index = days
    bench, stats = benchmark(cfg, days, initial) if "benchmark" in cfg else (None, {})
    metrics = performance(curve, account["fills"], initial, bench)
    return Result(curve.equity, curve.exposure, account["fills"], account["positions"], metrics, bench, stats)


def run_sleeve(candidates, settings):
    """單市場。傳入 load_core 的設定加 period，或給 market 與 period 自動讀快照。"""
    from quant_trader.backtest.core import load_core

    cfg = settings.copy()
    if "bars" not in cfg:
        data = next(x for x in load_core() if x["market"] == cfg["market"])
        cfg = dict(data, **cfg)
    names = candidates.sleeve.unique().tolist() if len(candidates) else [cfg.get("sleeve", "M")]
    if len(names) != 1:
        raise ValueError("只接受一個 sleeve")
    return simulate(group_signals(candidates, cfg), dict(cfg, sleeves=names))


def run_portfolio(candidates, settings):
    """sleeves 明列啟用的策略，空訊號仍保留額度。"""
    names = settings["sleeves"]
    if len(names) != len(set(names)) or not set(names) <= set(["M", "V", "E1", "E2", "E3"]):
        raise ValueError("策略不明或重複")
    frame = candidates[candidates.sleeve.isin(names)]
    return simulate(group_signals(frame, settings), settings)
