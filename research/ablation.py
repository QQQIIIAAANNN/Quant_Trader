"""在同一快照上診斷個股訊號。各組只調整決策，沿用相同指標和交易成本。"""
from dataclasses import replace

import pandas as pd

from quant_trader.backtest.dataset import load_dataset, snapshot_end
from quant_trader.backtest.engine import simulate
from quant_trader.backtest.metrics import summarize
from quant_trader.backtest.sweep import apply_overrides
from quant_trader.config import load_profile, resolve_path
from quant_trader.models import Market, Regime

# 固定原先的模型規格，避免日後修改正式排序時連基準也一起改掉。
REFERENCE = {
    "scoring.weights.relative_strength": .35,
    "scoring.weights.chain": .25,
    "scoring.weights.chips": .20,
    "scoring.weights.sentiment": .20,
    "supply_chain.min_strength": 0.,
    "technical.filters": ["macd"],
    "chips.enabled": True,
    "sentiment.enabled": False,
}
RANKING = {
    "full": {},
    "no_chain_score": {"scoring.weights.chain": 0.},
    "no_chips": {"scoring.weights.chips": 0.},
    "rs_only": {"scoring.weights.chips": 0., "scoring.weights.chain": 0.},
}
DIAGNOSTICS = {
    "no_chain": {"scoring.weights.chain": 0., "supply_chain.min_strength": None},
    "no_macd": {"technical.filters": []},
    "no_macro": {},
}


def choose_ranking(results):
    """只用樣本內。兩市場 Sharpe 均不可退步，平均相同時取較少因子。"""
    train = results[results.period == "in_sample"].pivot(index="variant", columns="market", values="sharpe")
    scores = train.loc[list(RANKING), ["TW", "US"]]
    eligible = scores[scores.ge(scores.loc["full"]).all(axis=1)]
    return max(eligible.index, key=lambda name: (eligible.loc[name].mean(), len(RANKING[name])))


def compare(data, settings, period):
    start, end = map(pd.Timestamp, settings["backtest"][period])
    initial = settings["capital"][data.market.value.lower()]["initial"]
    previous = {}
    for name, changes in (RANKING | DIAGNOSTICS).items():
        trial = apply_overrides(settings, changes)
        market = data
        if name == "no_macro":
            market = replace(data, regime=pd.Series([Regime.RISK_ON] * len(data.calendar), index=data.calendar, dtype=object))
        # 美股沒有法人分數，也沒有台股專用的產業鏈門檻。
        key = name
        if data.market is Market.US:
            key = {"no_chips": "full", "rs_only": "no_chain_score", "no_chain": "no_chain_score"}.get(name, name)
        if key not in previous:
            result = simulate(market, trial, start, end, initial)
            metrics = summarize(result.equity, result.trades, result.exposure)
            fills = {(f.day, f.ticker, f.side) for f in result.fills}
            previous[key] = metrics, fills
        metrics, fills = previous[key]
        if name == "full":
            original = fills
        print(period, data.market.value, name, round(metrics["sharpe"], 5), flush=True)
        yield dict(period=period, market=data.market.value, variant=name, **metrics,
                   added=len(fills - original), removed=len(original - fills))


def main():
    settings, universe = load_profile("stocks")
    settings = apply_overrides(settings, REFERENCE)
    markets = load_dataset(settings, universe, snapshot_end(settings))
    missing = set(markets[Market.TW].bars) - set(markets[Market.TW].chips)
    if missing:
        raise ValueError(f"無法檢驗法人加分，缺少籌碼資料 {sorted(missing)}")
    out = resolve_path(settings["data"]["reports_dir"]) / "validation"
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for period in ("in_sample", "out_of_sample"):
        for data in markets.values():
            rows.extend(compare(data, settings, period))
        results = pd.DataFrame(rows)
        if period == "in_sample":
            print("樣本內排序選擇", choose_ranking(results), flush=True)
    results.to_csv(out / "ablation.csv", index=False)


if __name__ == "__main__":
    main()
