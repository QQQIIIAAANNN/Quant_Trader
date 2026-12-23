"""回測報表：Markdown 摘要 + 權益曲線與交易明細 CSV。"""

import math
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from quant_trader.backtest.engine import BacktestResult
from quant_trader.backtest.html_report import write_html_report

METRIC_FORMATS = {
    "cagr": ("年化報酬", "{:.2%}"),
    "max_drawdown": ("最大回撤", "{:.2%}"),
    "sharpe": ("Sharpe", "{:.2f}"),
    "win_rate": ("勝率", "{:.1%}"),
    "profit_factor": ("獲利因子", "{:.2f}"),
    "avg_holding_days": ("平均持有天數", "{:.1f}"),
    "trade_count": ("交易次數", "{:.0f}"),
    "avg_exposure": ("平均持股比例", "{:.1%}"),
}


def summary_markdown(result: BacktestResult, title: str) -> str:
    lines = [f"# {title}", ""]
    for market, metrics in result.metrics.items():
        equity = result.accounts[market].equity
        lines += [
            f"## {market.value}（{equity.index[0].date()} ～ {equity.index[-1].date()}）",
            "",
            "| 指標 | 策略 | 買進持有 |",
            "|---|---|---|",
        ]
        benchmark = result.benchmark_metrics[market]
        for key, (label, pattern) in METRIC_FORMATS.items():
            lines.append(f"| {label} | {_format(metrics[key], pattern)} | {_format(benchmark[key], pattern)} |")
        lines.append("")
    return "\n".join(lines)


def write_report(result: BacktestResult, out_dir: Path, name: str, benchmarks: dict[str, str]) -> Path:
    """輸出 CSV、Markdown 摘要與 HTML 報表，回傳 HTML 路徑。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    for market, account in result.accounts.items():
        prefix = out_dir / f"{name}_{market.value.lower()}"
        pd.DataFrame(
            {
                "strategy": account.equity,
                "buy_and_hold": result.benchmark_equity[market],
                "exposure": account.exposure,
            }
        ).to_csv(f"{prefix}_equity.csv", index_label="date")
        trades = pd.DataFrame([asdict(t) | {"pnl": t.pnl} for t in account.trades])
        trades.to_csv(f"{prefix}_trades.csv", index=False)

    (out_dir / f"{name}_summary.md").write_text(summary_markdown(result, name), encoding="utf-8")
    return write_html_report(result, out_dir / f"{name}.html", f"回測報表：{name}", benchmarks)


def _format(value: float, pattern: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    if math.isinf(value):
        return "∞"
    return pattern.format(value)
