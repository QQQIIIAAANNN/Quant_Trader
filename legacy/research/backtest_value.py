"""價值策略單獨驗收。空樣本不計為零報酬。"""

import json

from quant_trader.backtest.core import PERIODS, load_core
from quant_trader.backtest.sleeve import run_sleeve
from quant_trader.config import resolve_path
from quant_trader.strategy.value import candidates, evaluate


def study(cfg, features):
    output = {}
    for protect in (True, False):
        frame = candidates(features, protect)
        key = "protected" if protect else "unprotected"
        output[key] = {}
        for name, period in PERIODS.items():
            subset = frame.loc[frame.date.between(*period)] if not frame.empty else frame
            if subset.empty:
                output[key][name] = None
                continue
            r = run_sleeve(frame, dict(cfg, period=period, sleeve="V"))
            output[key][name] = dict(
                r.metrics,
                observations=len(subset),
                symbols=subset.symbol.nunique(),
                first=str(subset.date.min().date()),
                last=str(subset.date.max().date()),
                entries=int((subset.action == "enter").sum()),
                benchmark=r.benchmark_metrics,
            )
    return output


def main():
    folder = resolve_path("reports/selection")
    folder.mkdir(parents=True, exist_ok=True)
    for cfg in load_core():
        features = evaluate(cfg)
        market = cfg["market"]
        features.to_parquet(folder / f"{market}_value.parquet", index=False)
        output = study(cfg, features)
        (folder / f"{market}_value.json").write_text(json.dumps(output, indent=2))
        print(market, len(features), flush=True)


if __name__ == "__main__":
    main()
