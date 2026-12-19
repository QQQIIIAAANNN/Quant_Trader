"""僅替換候選名單，固定相同產業分組、訊號、費用及總經環境。"""
from dataclasses import replace

import pandas as pd

from quant_trader.backtest.dataset import load_dataset, snapshot_end
from quant_trader.backtest.engine import simulate
from quant_trader.backtest.metrics import summarize
from quant_trader.config import load_profile, market_of, tradable_tickers
from research.broad.snapshot import OUT


def main():
    settings, universe = load_profile("broad")
    baseline = set(tradable_tickers(load_profile("stocks")[1]))
    start, end = map(pd.Timestamp, settings["backtest"]["out_of_sample"])
    dataset = load_dataset(settings, universe, snapshot_end(settings))
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for market, data in dataset.items():
        small = {s: b for s, b in data.bars.items() if s in baseline}
        expected = {t for t in baseline if market_of(t) == market}
        if expected - small.keys():
            raise ValueError(f"原始對照組缺少行情 {sorted(expected - small.keys())}")
        capital = settings["capital"][market.value.lower()]["initial"]
        for name, bars in [("original_pool", small), ("broad", data.bars)]:
            account = simulate(replace(data, bars=bars), settings, start, end, capital)
            result = summarize(account.equity, account.trades, account.exposure)
            records.append(dict(pool=name, market=market.value, symbols=len(bars), start=start, end=end, **result))
            print(records[-1], flush=True)
            account.equity.to_csv(OUT / f"{market.value}_{name}.csv")
    pd.DataFrame(records).to_csv(OUT / "pool_comparison.csv", index=False)


if __name__ == "__main__":
    main()
