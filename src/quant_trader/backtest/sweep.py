"""參數掃描：資料只載入一次，對每組 risk.* 參數各跑一次回測。

只支援 risk.* 參數（回測引擎逐日讀取）；技術指標或總經參數會改變已組裝的資料，需重新 load_dataset。
"""

import itertools

import pandas as pd

from quant_trader.backtest.engine import simulate
from quant_trader.backtest.metrics import summarize
from quant_trader.config import deep_merge
from quant_trader.models import Market, MarketData

SWEEPABLE_PREFIX = "risk."


def expand_grid(grid: dict[str, list]) -> list[dict]:
    """{"risk.a": [1, 2], "risk.b": [3]} → [{"risk.a": 1, "risk.b": 3}, {"risk.a": 2, "risk.b": 3}]"""
    invalid = [key for key in grid if not key.startswith(SWEEPABLE_PREFIX)]
    if invalid:
        raise ValueError(f"只支援 {SWEEPABLE_PREFIX}* 參數：{invalid}")
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*grid.values())]


def apply_overrides(settings: dict, overrides: dict) -> dict:
    nested: dict = {}
    for dotted, value in overrides.items():
        *parents, leaf = dotted.split(".")
        node = nested
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
    return deep_merge(settings, nested)


def run_sweep(
    dataset: dict[Market, MarketData], settings: dict, grid: dict[str, list], start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """每列一組參數；欄位含各市場 sharpe、cagr、max_drawdown、avg_exposure 與兩市場平均 Sharpe。"""
    rows = []
    for overrides in expand_grid(grid):
        trial = apply_overrides(settings, overrides)
        row = dict(overrides)
        for market, data in dataset.items():
            initial = trial["capital"][market.value.lower()]["initial"]
            account = simulate(data, trial, start, end, initial)
            metrics = summarize(account.equity, account.trades, account.exposure)
            for key in ("sharpe", "cagr", "max_drawdown", "avg_exposure"):
                row[f"{market.value.lower()}_{key}"] = metrics[key]
        row["mean_sharpe"] = sum(row[f"{m.value.lower()}_sharpe"] for m in dataset) / len(dataset)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("mean_sharpe", ascending=False, ignore_index=True)
