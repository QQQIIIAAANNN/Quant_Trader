"""月初換股與盤中停損研究。只讀固定快照，不寫模擬帳戶。"""
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from math import floor, isfinite

import pandas as pd

from quant_trader.backtest.costs import trade_cost
from quant_trader.backtest.metrics import cagr, max_drawdown, sharpe
from quant_trader.config import load_profile, market_of, resolve_path, tradable_tickers
from quant_trader.data.market import clean_ohlcv
from quant_trader.models import Market, Side
from quant_trader.signals.prices import above
from quant_trader.strategy.monthly import METHODS, signals, targets

STOP = .08
OUT = resolve_path("reports/swing")


def panels(profile, market, settings, universe):
    end = settings["backtest"]["out_of_sample"][1]
    directory = resolve_path(settings["data"]["cache_dir"])

    def cached(symbol):
        symbol = symbol.replace("^", "_")
        return clean_ohlcv(pd.read_parquet(directory / f"ohlcv_{symbol}_2003-01-01_{end}.parquet"))

    calendar = cached(universe["market_index"][market.value.lower()]).index
    benchmark = cached(settings["backtest"]["benchmarks"][market.value]).reindex(calendar)
    names = sorted(t for t in tradable_tickers(universe) if market_of(t) == market)
    if profile == "broad":
        panel = pd.read_parquet(resolve_path("data/broad") / f"{market.value}.parquet")
        panel = panel.loc[(panel.date <= end) & panel.symbol.isin(names)]
        calendar = calendar[calendar >= panel.date.min()]
    else:
        panel = pd.concat([cached(t).assign(symbol=t, segment=0) for t in names]).reset_index()
        panel["amount"] = panel.close * panel.volume
    table = panel.loc[panel.volume > 0].pivot(index="date", columns="symbol",
        values=["open", "high", "low", "close", "volume", "amount", "segment"]).reindex(calendar)
    return {k: table[k] for k in table.columns.levels[0]}, benchmark.reindex(calendar)


class PriceBreak(ValueError):
    pass


@dataclass
class Lot:
    shares: int
    entry: float
    paid: float
    mark: float
    segment: int


def reconcile(lot, ticker, day, segment, opening):
    if pd.isna(segment) or segment == lot.segment:
        return
    # 只調持倉單位，指標仍須在新區段重新暖身。公司行動來源見 docs/swing.md。
    if (ticker, day, lot.segment, segment) == ("5314.TWO", pd.Timestamp("2025-03-31"), 0, 1):
        if .9 <= opening * 20 / lot.mark <= 1.1:
            lot.mark /= 20
            lot.entry /= 20
            lot.shares *= 20
            lot.segment = segment
            return
    raise PriceBreak(f"{ticker} {day} 持有期間價格基準斷裂")


def stop_fill(opening, low, level):
    """預掛停損的日 K 近似。跳空時不假設能按停損價成交。"""
    if not 0 < opening < float("inf"):
        return None
    if not above(opening, level):
        return opening
    return level if 0 < low < float("inf") and not above(low, level) else None


def simulate(frame, indicators, market, settings, period, method, mode):
    score, rules = indicators
    entry, keep = rules[method]
    cfg = settings["risk"]
    costs = settings["costs"][market.value.lower()]
    cash = settings["capital"][market.value.lower()]["initial"]
    initial = cash
    close = frame["close"]
    rows = {k: v.to_numpy() for k, v in frame.items()}
    col = {t: i for i, t in enumerate(close.columns)}
    holdings, pending, curve, fills = {}, {}, [], []
    start, end = map(pd.Timestamp, period)

    def quote(field, t):
        return rows[field][i, col[t]]

    def sell(t, price, reason):
        nonlocal cash
        lot = holdings.pop(t)
        cost = trade_cost(market, Side.SELL, price, lot.shares, costs)
        net = lot.shares * price - cost
        cash += net
        pending.pop(t, None)
        fills.append(dict(day=day, ticker=t, side="SELL", shares=lot.shares, price=price,
                          cost=cost, reason=reason, pnl=net - lot.paid,
                          level=lot.entry * (1 - STOP) if mode != "none" else None))

    def can_sell(t):
        if not 0 < quote("open", t) < float("inf"):
            return False
        # 台股開盤接近跌停，保守順延。不以盤中最高價推斷開盤成交。
        return market != Market.TW or above(quote("open", t), holdings[t].mark * .905)

    for i, day in enumerate(close.index):
        if not start <= day <= end or not i:
            continue
        prior = close.index[i-1]
        for t, lot in holdings.items():
            reconcile(lot, t, day, quote("segment", t), quote("open", t))
        desired = []
        if day.to_period("M") != prior.to_period("M"):
            desired = targets(score.iloc[i-1], entry.iloc[i-1], keep.iloc[i-1], holdings, cfg["max_positions"])
            for t in sorted(holdings.keys() - set(desired)):
                pending.setdefault(t, "rotation")
        blocked = set(pending)
        for t, reason in list(pending.items()):
            if can_sell(t):
                sell(t, quote("open", t), reason)
        budget = (curve[-1]["equity"] if curve else initial) * min(cfg["max_position_pct"],
                        cfg["risk_per_trade"] / STOP, 1 / cfg["max_positions"])
        for t in desired:
            price = quote("open", t)
            if t in holdings or t in blocked or len(holdings) >= cfg["max_positions"] or not 0 < price < float("inf"):
                continue
            if quote("segment", t) != rows["segment"][i-1, col[t]]:
                continue
            if market == Market.TW and not above(rows["close"][i-1, col[t]] * 1.095, price):
                continue
            shares = floor(min(cash, budget) / (price * 1.01))
            if shares < 1:
                continue
            cost = trade_cost(market, Side.BUY, price, shares, costs)
            paid = price * shares + cost
            if paid > cash:
                continue
            cash -= paid
            holdings[t] = Lot(shares, price, paid, price, quote("segment", t))
            fills.append(dict(day=day, signal=prior, ticker=t, side="BUY", shares=shares,
                              price=price, cost=cost, reason=method,
                              level=price * (1 - STOP) if mode != "none" else None))
        for t, lot in list(holdings.items()):
            level = lot.entry * (1 - STOP)
            if mode == "intraday" and 0 < quote("open", t) < float("inf"):
                price = stop_fill(quote("open", t), quote("low", t), level)
                if price is not None:
                    if can_sell(t):
                        sell(t, price, "stop")
                        continue
                    pending[t] = "stop"
            if isfinite(quote("close", t)):
                lot.mark = quote("close", t)
                if mode == "close" and not above(lot.mark, level):
                    pending[t] = "stop"
        invested = sum(lot.mark * lot.shares for lot in holdings.values())
        curve.append(dict(day=day, equity=cash + invested, exposure=invested/(cash + invested)))
    return pd.DataFrame(curve).set_index("day"), pd.DataFrame(fills)


def benchmark_curve(bars, market, settings, period):
    bars = bars.loc[slice(*period)]
    money = settings["capital"][market.value.lower()]["initial"]
    valid = bars.loc[(bars.open > 0) & (bars.volume > 0)]
    start, price = valid.index[0], valid.open.iloc[0]
    shares = int(money / price)
    paid = 0
    while shares > 0:
        paid = shares * price + trade_cost(market, Side.BUY, price, shares, settings["costs"][market.value.lower()], True)
        if paid <= money:
            break
        shares -= 1
    invested = (bars.close.ffill() * shares).where(bars.index >= start, 0.)
    equity = (invested + money - paid).where(bars.index >= start, money)
    return pd.DataFrame(dict(equity=equity, exposure=invested / equity))


def metrics(curve, fills, initial):
    equity = curve.equity
    pnl = fills["pnl"].dropna() if "pnl" in fills else pd.Series(dtype=float)
    equity = pd.concat([pd.Series([initial], index=[equity.index[0] - pd.Timedelta(days=1)]), equity])
    return dict(total=equity.iloc[-1]/initial-1, cagr=cagr(equity), drawdown=max_drawdown(equity),
                sharpe=sharpe(equity), exposure=curve.exposure.mean(), exits=len(pnl), wins=pnl.gt(0).mean(),
                stops=int(fills.reason.eq("stop").sum()) if len(fills) else 0)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    records, trades = [], []
    for profile in ["stocks", "broad"]:
        settings, universe = load_profile(profile)
        for market in Market:
            frame, benchmark = panels(profile, market, settings, universe)
            indicators = signals(frame, market)
            initial = settings["capital"][market.value.lower()]["initial"]
            for name in (["in_sample", "out_of_sample"] if profile == "stocks" else ["out_of_sample"]):
                period = settings["backtest"][name]
                key = dict(pool=profile, market=market.value, sample=name)
                curve = benchmark_curve(benchmark, market, settings, period)
                records.append(dict(**key, method="benchmark", stop="-", **metrics(curve, pd.DataFrame(), initial)))
                for method in METHODS:
                    for mode in ("none", "close", "intraday"):
                        try:
                            curve, fills = simulate(frame, indicators, market, settings, period, method, mode)
                        except PriceBreak as exc:
                            records.append(dict(**key, method=method, stop=mode, error=str(exc)))
                            continue
                        records.append(dict(**key, method=method, stop=mode, **metrics(curve, fills, initial)))
                        file = f"{profile}_{market.value}_{name}_{method}_{mode}"
                        if not fills.empty:
                            trades.append(fills.assign(**key, method=method, stop=mode))
                        fills.to_csv(OUT / (file + "_fills.csv"), index=False)
                        curve.to_csv(OUT / (file + "_equity.csv"))
                print(key, flush=True)
    summary = pd.DataFrame(records)
    summary.to_csv(OUT / "summary.csv", index=False)
    temp = resolve_path("data/swing.tmp.sqlite")
    with closing(sqlite3.connect(temp)) as db:
        summary.to_sql("results", db, index=False, if_exists="replace")
        pd.concat(trades, ignore_index=True).to_sql("trades", db, index=False, if_exists="replace")
    temp.replace(resolve_path("data/swing.sqlite"))


if __name__ == "__main__":
    main()
