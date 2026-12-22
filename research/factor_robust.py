"""月選股候選的穩健度：持股檔數、成本加倍、與 ETF 各半、逐年勝負。

    python -m research.factor_robust TW mom_12_1+sue mom_12_1+revenue_yoy
"""

import argparse

import pandas as pd

from quant_trader.backtest.periods import PERIODS
from quant_trader.config import resolve_path
from quant_trader.strategy.ranking import combine
from research.factors import backtest, measure, prepare, top_picks

SIZES = (5, 10, 20, 30)


def score_of(ctx, name):
    parts = name.split("+")
    return ctx["singles"][name] if len(parts) == 1 else combine([ctx["singles"][x] for x in parts], ctx["mask"])


def half_etf(equity, etf):
    """策略與 ETF 各半，每月初再平衡。"""
    returns = {"s": equity.pct_change(fill_method=None), "e": etf.pct_change(fill_method=None)}
    daily = pd.concat(returns, axis=1).dropna()
    months = daily.index.to_period("M")
    value, path = 1.0, []
    for _, block in daily.groupby(months):
        growth = (1 + block).cumprod()
        curve = value * (0.5 * growth.s + 0.5 * growth.e)
        path.append(curve)
        value = curve.iloc[-1]
    return pd.concat(path)


def variants(ctx, name):
    score, mask, ends, close = score_of(ctx, name), ctx["mask"], ctx["ends"], ctx["close"]
    buy, sell = ctx["costs"]
    etf = ctx["p"]["benchmark"].loc[ctx["floor"]:]
    curves = {f"top{n}": backtest(top_picks(score, mask, ends, n=n), close, buy, sell) for n in SIZES}
    curves["top10_cost_x2"] = backtest(top_picks(score, mask, ends, n=10), close, 2 * buy, 2 * sell)
    curves["top10_half_etf"] = half_etf(curves["top10"], etf)
    curves["ETF"] = etf
    return curves


def summary(curves, floor):
    rows = {}
    for label, equity in curves.items():
        row = {}
        for period, span in PERIODS.items():
            for k, v in measure(equity, span, floor).items():
                row[f"{period}_{k}"] = v
        rows[label] = row
    return pd.DataFrame(rows).T


def yearly(curves):
    frame = pd.DataFrame({k: curves[k] for k in ("top10", "ETF")}).dropna()
    annual = frame.groupby(frame.index.year).agg(lambda x: x.iloc[-1] / x.iloc[0] - 1)
    annual["excess"] = annual.top10 - annual.ETF
    return annual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("market")
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    ctx = prepare(args.market)
    folder = resolve_path("reports/factors")
    folder.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        curves = variants(ctx, name)
        table, annual = summary(curves, ctx["floor"]), yearly(curves)
        table.to_csv(folder / f"robust_{args.market}_{name}.csv")
        annual.to_csv(folder / f"yearly_{args.market}_{name}.csv")
        print(args.market, name)
        print(table.round(3).to_string())
        beat = (annual.excess > 0).sum()
        print(f"逐年勝過 ETF：{beat}/{len(annual)} 年")
        print(annual.round(3).to_string())


if __name__ == "__main__":
    main()
