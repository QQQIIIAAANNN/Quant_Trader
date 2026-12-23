import json
import re

import pandas as pd

from quant_trader.backtest.engine import BacktestResult, simulate
from quant_trader.backtest.html_report import weekly_sample, write_html_report
from quant_trader.backtest.metrics import buy_and_hold, summarize
from quant_trader.backtest.report import summary_markdown
from quant_trader.models import Market


def _result(synthetic_data) -> BacktestResult:
    dataset, settings = synthetic_data
    result = BacktestResult({}, {}, {}, {})
    for market, data in dataset.items():
        account = simulate(data, settings, data.calendar[210], data.calendar[-1], 100_000)
        hold = buy_and_hold(data.benchmark.loc[account.equity.index[0] :], 100_000)
        result.accounts[market] = account
        result.metrics[market] = summarize(account.equity, account.trades, account.exposure)
        result.benchmark_equity[market] = hold
        result.benchmark_metrics[market] = summarize(hold, [])
    return result


def test_weekly_sample_uses_last_trading_day_and_worst_drawdown():
    days = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-05", "2024-01-08"])
    daily = pd.DataFrame(
        {
            "strategy": [1.0, 2.0, 3.0, 4.0],
            "drawdown_strategy": [0.0, -0.3, -0.1, 0.0],
            "drawdown_hold": [0.0, 0.0, 0.0, 0.0],
            "exposure": [0.0, 1.0, 1.0, 0.5],
        },
        index=days,
    )
    weekly = weekly_sample(daily)
    assert weekly.index.tolist() == [pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-08")]
    assert weekly["strategy"].tolist() == [3.0, 4.0]
    assert weekly["drawdown_strategy"].iloc[0] == -0.3
    assert weekly["exposure"].iloc[0] == 2 / 3


def test_html_report_embeds_valid_json(synthetic_data, tmp_path):
    result = _result(synthetic_data)
    path = write_html_report(result, tmp_path / "r.html", "測試", {"TW": "0050.TW", "US": "SPY"})
    html = path.read_text(encoding="utf-8")
    raw = re.search(r'<script type="application/json" id="report-data">(.*?)</script>', html, re.S).group(1)
    payload = json.loads(raw)
    assert [m["name"] for m in payload["markets"]] == ["台股", "美股"]
    market = payload["markets"][0]
    assert len(market["dates"]) == len(market["strategy"]) == len(market["exposure"])
    assert "NaN" not in raw and "__" not in html


def test_summary_markdown_lists_both_markets(synthetic_data):
    text = summary_markdown(_result(synthetic_data), "t")
    assert "## TW" in text and "## US" in text and Market.TW.value in text
