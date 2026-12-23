"""參數掃描：原始資料只抓一次，每組參數各自重算訊號並回測。

參數以點號表示設定路徑，例如 risk.trailing_stop_atr、technical.setups、regime.exposure_cap.NEUTRAL。
"""

import itertools

import pandas as pd

from quant_trader.backtest.dataset import RawData, build_dataset
from quant_trader.backtest.engine import simulate
from quant_trader.backtest.metrics import summarize
from quant_trader.config import deep_merge

METRIC_COLUMNS = ("sharpe", "cagr", "max_drawdown", "avg_exposure", "trade_count")


def expand_grid(grid: dict[str, list]) -> list[dict]:
    """{"risk.a": [1, 2], "risk.b": [3]} → [{"risk.a": 1, "risk.b": 3}, {"risk.a": 2, "risk.b": 3}]"""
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
    raw: RawData, settings: dict, universe: dict, grid: dict[str, list], start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """每列一組參數；欄位含各市場 METRIC_COLUMNS 與兩市場平均 Sharpe，依平均 Sharpe 由高到低排序。"""
    rows = []
    for overrides in expand_grid(grid):
        trial = apply_overrides(settings, overrides)
        dataset = build_dataset(raw, trial, universe)
        row = dict(overrides)
        for market, data in dataset.items():
            initial = trial["capital"][market.value.lower()]["initial"]
            account = simulate(data, trial, start, end, initial)
            metrics = summarize(account.equity, account.trades, account.exposure)
            for key in METRIC_COLUMNS:
                row[f"{market.value.lower()}_{key}"] = metrics[key]
        row["mean_sharpe"] = sum(row[f"{m.value.lower()}_sharpe"] for m in dataset) / len(dataset)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("mean_sharpe", ascending=False, ignore_index=True)
