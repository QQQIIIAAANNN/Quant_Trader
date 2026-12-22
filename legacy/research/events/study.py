"""歷史事件研究。只使用已有行情快取，通過研究篩選再執行單策略回測。"""

from datetime import date

import pandas as pd
from quant_trader.backtest.costs import trade_cost
from quant_trader.config import CONFIG_DIR, load_yaml, resolve_path
from quant_trader.models import Market, Side
from quant_trader.data import fundamentals
from quant_trader.data.events import universe
from quant_trader.strategy.event import ZONES, revenue, earnings, dividends

SETTINGS = load_yaml(CONFIG_DIR / "settings.yaml")
WINDOWS = {"IS": ("2007-01-01", "2016-12-31"), "OOS": ("2017-01-01", "2025-12-18")}


def payout_cost(amount, rate):
    return amount * (rate + (0.0211 if amount >= 20000 else 0))


def net(market, entry, exit, dividend=0, tax_rate=0):
    cfg = SETTINGS["costs"][market.lower()]
    shares = int(SETTINGS["capital"][market.lower()]["initial"] // entry)
    if not shares:
        return float("nan")
    cost = lambda side, p: trade_cost(Market(market), side, p, shares, cfg)
    paid = entry * shares + cost(Side.BUY, entry)
    cash = dividend * shares
    return (
        exit * shares - cost(Side.SELL, exit) + cash - payout_cost(cash, tax_rate)
    ) / paid - 1


def raw_close(symbol):
    """台股填息需要未還原股利的收盤價；與行情快照同截止日快取。"""
    from quant_trader.backtest.core import END
    from quant_trader.data.market import fetch_raw_close
    from quant_trader.data.store import cached

    name = f"raw_{symbol}_2003-01-01_{END}"
    return cached(name, lambda: fetch_raw_close(symbol, date(2003, 1, 1), END), resolve_path("data/cache"))


def prices_for(market):
    result = {}
    for symbol in universe()[market]:
        paths = list(resolve_path("data/cache").glob(f"ohlcv_{symbol}_*.parquet"))
        if paths:
            frame = pd.read_parquet(
                max(paths, key=lambda p: p.stat().st_size)
            ).sort_index()
            frame = frame.loc[~frame.index.duplicated()]
            if market == "TW":
                frame = frame.join(raw_close(symbol), how="left")
            result[symbol] = frame
    return result


def study(events, prices, market):
    if not prices:
        return pd.DataFrame()
    opens = pd.DataFrame({s: p.open for s, p in prices.items()}).sort_index()
    closes = pd.DataFrame({s: p.close for s, p in prices.items()}).reindex(opens.index)
    calendar = opens.index
    benchmarks = {}
    samples = []
    for r in events:
        day = r["stamp"].tz_convert(ZONES[market]).tz_localize(None).normalize()
        i = calendar.searchsorted(day, side="right")
        j = i + r["days"] - 1
        if j >= len(calendar):
            continue
        window = next(
            (
                w
                for w, (a, b) in WINDOWS.items()
                if pd.Timestamp(a) <= day and calendar[j] <= pd.Timestamp(b)
            ),
            None,
        )
        if not window:
            continue
        if (i, j) not in benchmarks:
            returns = {
                s: net(market, opens[s].iat[i], closes[s].iat[j])
                for s in prices
                if opens[s].iat[i] > 0 and closes[s].iat[j] > 0
            }
            benchmarks[i, j] = returns, pd.Series(returns, dtype=float).mean()
        returns, benchmark = benchmarks[i, j]
        if r["symbol"] in returns:
            value = returns[r["symbol"]]
            samples.append(
                dict(
                    r,
                    market=market,
                    window=window,
                    year=day.year,
                    entry=calendar[i],
                    exit=calendar[j],
                    net=value,
                    excess=value - benchmark,
                )
            )
    if not samples:
        return pd.DataFrame()
    frame = pd.DataFrame(samples).sort_values("entry")
    keys = ["market", "window", "rule", "season", "days"]
    frame["independent"] = False
    for _, group in frame.groupby(keys + ["symbol"]):
        last = pd.Timestamp.min
        for idx, row in group.iterrows():
            if row.entry > last:
                frame.at[idx, "independent"] = True
                last = row.exit

    def stats(cols):
        return (
            frame.groupby(cols)
            .agg(
                events=("symbol", "size"),
                nonoverlap=("independent", "sum"),
                net=("net", "mean"),
                excess=("excess", "mean"),
            )
            .reset_index()
        )

    return pd.concat(
        [stats(keys).assign(year="all"), stats(keys + ["year"])], ignore_index=True
    )


def select(table):
    train = table[(table.window == "IS") & (table.year == "all") & (table.excess > 0)]
    return train.sort_values(
        ["excess", "days"], ascending=[False, True]
    ).drop_duplicates(["market", "rule", "season"])


def signals(market, prices):
    for s, p in prices.items():
        frame = fundamentals.load(market, [s], "2026-12-01 13:00")
        for kind, rows in frame.groupby("kind"):
            if kind == "MonthRevenue":
                yield from revenue(rows)
            elif kind in ("FinancialStatements", "SEC"):
                yield from earnings(rows, market)
            elif kind == "DividendResult":
                notices = frame[frame.kind == "Dividend"].groupby("period").available_at.min().to_dict()
                yield from dividends(rows.assign(announced_at=[notices.get(d) for d in rows.period]), p)


def evaluate(rows, table, cfg, folder):
    from quant_trader.backtest.sleeve import run_sleeve
    from quant_trader.backtest.core import PERIODS
    from quant_trader.strategy.event import candidates, reversals, write_candidates
    import json

    market = cfg["market"]
    selected = select(table).copy()
    selected["sleeve"] = selected.rule.str[:2]
    for sleeve, choices in selected.groupby("sleeve"):
        # 同一袖套只選一組規則，避免用樣本外績效挑選同日競爭訊號。
        eligible = choices[choices.rule != "E3_pre"]
        if eligible.empty:
            continue
        rule = eligible.iloc[0]
        accepted = [
            r
            for r in rows
            if (r["rule"], r["days"], r["season"])
            == (rule.rule, rule.days, rule.season)
        ]
        exits = list(
            reversals(
                market,
                {r["symbol"] for r in accepted},
                rule.rule,
                rule.days,
                "2026-12-01 13:00",
            )
        )
        frame = candidates(exits + accepted, market, cfg["calendar"])
        scores = {
            k: run_sleeve(frame, dict(cfg, period=v, sleeve=sleeve)).metrics
            for k, v in PERIODS.items()
        }
        (folder / f"{market}_{sleeve}.json").write_text(
            json.dumps(scores, default=str), encoding="utf-8"
        )
        write_candidates(frame, scores["IS"], scores["OOS"], cfg["calendar"])


def main():
    folder = resolve_path("reports/events")
    folder.mkdir(exist_ok=True, parents=True)
    for market in ZONES:
        prices = prices_for(market)
        if set(prices) != set(universe()[market]):
            print(market, "行情不完整", len(prices), "/", len(universe()[market]))
            continue
        rows = list(signals(market, prices))
        table = study(rows, prices, market)
        if not table.empty:
            table.to_csv(folder / f"{market}_study.csv", index=False)
            select(table).to_csv(folder / f"{market}_selected.csv", index=False)
            from quant_trader.backtest.core import load_core

            cfg = next(x for x in load_core() if x["market"] == market)
            evaluate(rows, table, cfg, folder)
        print(market, len(table))


if __name__ == "__main__":
    main()
