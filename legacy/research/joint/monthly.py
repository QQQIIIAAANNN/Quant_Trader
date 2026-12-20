"""月底收盤排名，次一交易日開盤調整到等權。只做多，沿用現有交易成本。"""
import numpy as np
import pandas as pd

from quant_trader.backtest.costs import trade_cost
from quant_trader.config import load_profile
from quant_trader.models import Market, Side
from research.indexed.encode import CFG, series
from research.joint.inputs import OUT
from research.joint.network import STAGES, REMOVE

SETTINGS = load_profile("stocks")[0]
LIMIT = SETTINGS["risk"]["max_positions"]
METHODS = ["hold", "equal", "momentum", "full", *["rank_"+key for key in STAGES],
           *["rank_no_"+key for key in REMOVE]]


def dates_to_trade(calendar):
    months = calendar.to_period("M")
    return [(calendar[i], calendar[i+1]) for i in np.flatnonzero(months[:-1] != months[1:])]


def cost(market, value):
    return trade_cost(Market(market), Side.BUY if value > 0 else Side.SELL,
                      abs(value), 1, SETTINGS["costs"][market.lower()])


def rebalance(market, cash, holdings, opening, previous, picks):
    """停牌舊持股保留並凍結名額。新買單缺開盤價則保留現金，不用盤後資訊遞補。"""
    valid = np.isfinite(opening) & (opening > 0)
    value = holdings * np.where(valid, opening, np.nan_to_num(previous))
    nav = cash + value.sum()
    locked = (holdings > 0) & ~valid
    room = max(0, len(picks) - int(locked.sum()))
    target = value * locked
    choices = [i for i in picks if not locked[i]][:room]
    if room and choices:
        target[choices] = (nav - value[locked].sum()) / room
    target[~valid] = value[~valid]
    changes = target - value
    changes[np.abs(changes) < 1e-7] = 0.
    orders = np.zeros_like(changes)
    fees = 0.
    for i in np.flatnonzero(changes < 0):
        fee = cost(market, changes[i])
        if -changes[i] <= fee:
            continue
        fees += fee
        cash -= changes[i] + fee
        orders[i] = changes[i]
        holdings[i] = target[i] / opening[i]
    buy = np.flatnonzero(changes > 0)
    if len(buy):
        # 總費用以未縮減買單估計，等比例縮小後仍可支付最低手續費。
        budget = max(0., cash - sum(cost(market, changes[i]) for i in buy))
        ratio = min(1., budget / changes[buy].sum())
        for i in buy:
            amount = changes[i] * ratio
            fee = cost(market, amount)
            if amount <= fee or amount + fee > cash + 1e-7:
                continue
            fees += fee
            cash -= amount + fee
            orders[i] = amount
            holdings[i] += amount / opening[i]
    if cash < -1e-6 or (holdings < 0).any():
        raise ValueError("禁止融資或放空")
    return max(0., cash), nav, fees, orders


def prices(market):
    spec = CFG["markets"][market]
    calendar = series(spec["index"], market).index
    bars = {s: series(s, market).reindex(calendar) for s in spec["symbols"]}
    opening = pd.DataFrame({s: x.open for s, x in bars.items()})
    closing = pd.DataFrame({s: x.close for s, x in bars.items()})
    return opening, closing


def simulate(market, method, opening, closing, forecasts, start, end):
    capital = SETTINGS["capital"][market.lower()]["initial"]
    cash = float(capital)
    cal = opening.index
    symbols = np.asarray(opening.columns)
    holdings = np.zeros(len(symbols))
    stack = closing.ffill().to_numpy()
    opens = opening.to_numpy()
    sessions = cal[(cal >= start) & (cal <= end)]
    last = cal.get_loc(sessions[-1])
    rows, trades = [], []
    wealth = pd.Series(cash, index=sessions)
    for signal, day in dates_to_trade(cal):
        if signal < start or day > end:
            continue
        group = forecasts.get(signal)
        skip = group is None or len(group) < LIMIT
        if skip:
            names = []
        elif method in ("hold", "equal"):
            names = group.symbol
        else:
            names = group.sort_values([method, "symbol"], ascending=[False, True]).symbol.iloc[:LIMIT]
        picks = opening.columns.get_indexer(names)
        if (picks < 0).any():
            raise ValueError("選股代號不符")
        i = cal.get_loc(day)
        if skip or (method == "hold" and holdings.any()):
            nav = cash + holdings @ np.where(np.isfinite(opens[i]), opens[i], np.nan_to_num(stack[i-1]))
            fee, orders = 0., np.zeros_like(holdings)
        else:
            cash, nav, fee, orders = rebalance(market, cash, holdings, opens[i], stack[i-1], picks)
        if rows:
            rows[-1].update(end=day, net=nav/rows[-1]["nav"]-1, complete=True)
        rows.append(dict(signal=signal, entry=day, nav=nav, cash=cash, cost=fee, skipped=skip,
                         turnover=np.abs(orders).sum()/nav, holdings=" ".join(symbols[holdings > 0])))
        for j in np.flatnonzero(orders):
            trades.append(dict(signal=signal, date=day, symbol=symbols[j], value=orders[j],
                               fee=cost(market, orders[j]), price=opens[i, j]))
        # 日終還原淨值，缺報價沿用前收只供估值。交易只用當日實際開盤。
        stop = min(last+1, cal.searchsorted(day + pd.offsets.MonthBegin(1)))
        wealth.loc[cal[i:stop]] = cash + np.nan_to_num(stack[i:stop]) @ holdings
    if not rows:
        raise ValueError("沒有可執行的月末訊號")
    rows[-1].update(end=sessions[-1], net=wealth.iloc[-1]/rows[-1]["nav"]-1, complete=False)
    monthly = pd.DataFrame(rows)
    years = (sessions[-1]-sessions[0]).days / 365.25
    result = dict(total=wealth.iloc[-1]/capital-1, cagr=(wealth.iloc[-1]/capital)**(1/years)-1,
                  drawdown=(wealth / wealth.cummax() - 1).min(), turnover=monthly.turnover.mean(),
                  costs=monthly.cost.sum(), months=int(monthly.complete.sum()), orders=len(trades))
    return result, monthly, pd.DataFrame(trades), wealth


def run():
    summary, months, orders, curves = [], [], [], []
    for m in CFG["markets"]:
        opening, closing = prices(m)
        momentum = closing.pct_change(60, fill_method=None)
        for phase in ["validation", "test"]:
            table = pd.read_parquet(OUT / f"{phase}.parquet")
            f = table[(table.market == m) & (table.is_index == 0) & (table.horizon == CFG["primary"])].copy()
            f["momentum"] = momentum.to_numpy()[opening.index.get_indexer(f.date), opening.columns.get_indexer(f.symbol)]
            signals = dict(list(f.groupby("date")))
            period = (CFG["folds"][0], pd.Timestamp(CFG["holdout"]) - pd.Timedelta(days=1))
            if phase == "test":
                period = (CFG["holdout"], CFG["end"])
            start, end = map(pd.Timestamp, period)
            for method in METHODS:
                info = dict(market=m, phase=phase, method=method)
                stats, monthly, trades, nav = simulate(m, method, opening, closing, signals, start, end)
                summary.append(dict(**info, **stats))
                months.append(monthly.assign(**info))
                if method == "rank_full":
                    orders.append(trades.assign(**info))
                curves.append(nav.rename("nav").rename_axis("date").reset_index().assign(**info))
    pd.DataFrame(summary).to_csv(OUT / "portfolios.csv", index=False)
    pd.concat(months).to_csv(OUT / "months.csv", index=False)
    pd.concat(orders).to_csv(OUT / "orders.csv", index=False)
    pd.concat(curves).to_parquet(OUT / "curves.parquet", index=False)


if __name__ == "__main__":
    run()
