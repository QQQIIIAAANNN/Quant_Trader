"""依固定門檻逐市場選拔，僅輸出研究結果，不自動覆寫模擬盤。"""

import json
from functools import lru_cache
from itertools import combinations
from math import isfinite

import pandas as pd

from quant_trader.backtest.core import PERIODS, load_core
from quant_trader.backtest.sleeve import COLUMNS, run_portfolio
from quant_trader.config import CONFIG_DIR, load_yaml, resolve_path
from quant_trader.portfolio import read_reviews
from quant_trader.strategy import momentum, value
from quant_trader.strategy.candidates import read_events

NAMES = ("M", "V", "E1", "E2", "E3")


def qualifies(stats):
    ins, out = stats["IS"], stats["OOS"]
    return (
        all(isfinite(s["sharpe"]) for s in (ins, out))
        and out["sharpe"] >= 0.7 * ins["sharpe"]
        and out["cagr"] > 0
    )


def improves(before, after):
    return (
        after["sharpe"] > before["sharpe"] or after["max_drawdown"] - before["max_drawdown"] >= 0.02 - 1e-12
    )


def decide(eligible):
    passed = {names: s for names, s in eligible.items() if s["OOS"]["max_drawdown"] >= -0.20}
    field = "sharpe" if passed else "calmar"

    def order(names):
        score = eligible[names]["IS"][field]
        return (
            -(score if isfinite(score) else -float("inf")),
            len(names),
            tuple(NAMES.index(s) for s in names),
        )

    return min(passed or eligible, key=order, default=()), bool(passed)


def selection(cfg, frames, unprotected, reviews=None):
    @lru_cache(None)
    def measure(names, variant="base"):
        data = [unprotected if variant == "trap" and n == "V" else frames[n] for n in names]
        frame = pd.concat(data, ignore_index=True) if data else pd.DataFrame(columns=COLUMNS)
        params = cfg["portfolio"].copy()
        adjusted = dict(cfg, sleeves=list(names), portfolio=params)
        if variant == "brake":
            params.update(half_drawdown=2.0, stop_drawdown=2.0)
        elif variant in ("sector_cap", "symbol_cap"):
            params[variant] = 1.0
        elif variant == "budgets":
            params["shared_budget"] = True
        elif variant == "atr":
            params["equal_size"] = True
        elif variant == "macro":
            adjusted["regimes"] = pd.Series("RISK_ON", index=cfg["calendar"])
        elif variant == "review":
            adjusted["reviews"] = reviews
        return {
            name: run_portfolio(frame, dict(adjusted, period=period)).metrics
            for name, period in PERIODS.items()
        }

    available = [s for s in NAMES if not frames[s].empty]
    solo = {s: measure((s,)) for s in available}
    passed = [s for s in available if qualifies(solo[s])]
    eligible = {}
    trials = {}
    for count in range(1, len(passed) + 1):
        for names in combinations(passed, count):
            if count > 1 and names[:-1] not in eligible:
                continue
            stats = measure(names)
            accept = count == 1 or improves(eligible[names[:-1]]["IS"], stats["IS"])
            trials["+".join(names)] = dict(accepted=accept, stats=stats)
            if accept:
                eligible[names] = stats
    live, gate = decide(eligible)
    ablation = {"base": measure(live)}
    for s in NAMES:
        ablation["without_" + s] = measure(tuple(n for n in live if n != s))
    for variant in ("trap", "brake", "sector_cap", "symbol_cap", "macro", "budgets", "atr"):
        ablation["without_" + variant] = measure(live, variant)
    if reviews:
        ablation["with_review"] = measure(live, "review")
    return dict(solo=solo, qualified=passed, trials=trials, selected=live, gate=gate, ablation=ablation)


def main():
    folder = resolve_path("reports/selection")
    folder.mkdir(parents=True, exist_ok=True)
    paper = load_yaml(CONFIG_DIR / "settings_paper.yaml")
    cutoff = load_yaml(CONFIG_DIR / "llm.yaml")["cutoff"]
    for cfg in load_core():
        market = cfg["market"]
        features = pd.read_parquet(folder / f"{market}_value.parquet")
        frames = {"M": momentum.candidates(cfg, paper["momentum"]), "V": value.candidates(features)}
        for sleeve in NAMES[2:]:
            frames[sleeve] = read_events(market, sleeve, PERIODS["IS"][0], PERIODS["holdout"][1])
        reviews = read_reviews(market, cfg["calendar"], cutoff)
        result = selection(cfg, frames, value.candidates(features, False), reviews)
        print(market, result["selected"], result["gate"], flush=True)
        (folder / f"{market}_portfolio.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
