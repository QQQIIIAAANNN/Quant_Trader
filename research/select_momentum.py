"""先選樣本內，再檢查鎖定版本。"""

import json
from math import isfinite
from statistics import mean

from quant_trader.backtest.core import PERIODS, load_core
from quant_trader.backtest.sleeve import group_signals, simulate
from quant_trader.config import CONFIG_DIR, load_yaml, resolve_path
from quant_trader.strategy.momentum import candidates


def choose(records):
    pairs = {}
    for r in records:
        if r["period"] == "IS":
            pairs.setdefault((r["method"], r["profile"]), {})[r["market"]] = r["sharpe"]
    valid = {
        pair: mean(scores.values())
        for pair, scores in pairs.items()
        if set(scores) == {"TW", "US"} and all(map(isfinite, scores.values()))
    }
    return max(valid, key=valid.get)


def run():
    sweep = load_yaml(CONFIG_DIR / "sweep_portfolio.yaml")
    prepared = {}
    rows = []

    def evaluate(market, method, profile, period):
        data, groups = prepared[market, method]
        cfg = dict(
            data,
            portfolio=data["portfolio"] | sweep["profiles"][profile],
            period=PERIODS[period],
            sleeves=["M"],
        )
        result = simulate(groups, cfg)
        rows.append(
            dict(
                market=market,
                method=method,
                profile=profile,
                period=period,
                **result.metrics,
                benchmark=result.benchmark_metrics,
            )
        )
        print(market, method, profile, period, result.metrics["sharpe"], flush=True)

    for data in load_core():
        market = data["market"]
        for method in sweep["methods"]:
            prepared[market, method] = data, group_signals(candidates(data, method), data)
            for profile in sweep["profiles"]:
                evaluate(market, method, profile, "IS")
    method, profile = choose(rows)
    for market in ("TW", "US"):
        for period in ("OOS", "holdout"):
            evaluate(market, method, profile, period)
    path = resolve_path("reports/selection/momentum.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run()
