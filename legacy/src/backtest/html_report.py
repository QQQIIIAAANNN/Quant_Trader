"""互動式 HTML 回測報表（單一檔案，無外部相依）。"""

import json
import math
from datetime import datetime
from pathlib import Path

import pandas as pd

from quant_trader.backtest.engine import BacktestResult
from quant_trader.models import Market

TEMPLATE = Path(__file__).with_name("report_template.html")
MARKET_NAMES = {Market.TW: ("台股", "TWD"), Market.US: ("美股", "USD")}


def write_html_report(result: BacktestResult, path: Path, title: str, benchmarks: dict[str, str]) -> Path:
    payload = report_payload(result, title, benchmarks)
    data = json.dumps(_clean(payload), ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__TITLE__", title).replace("__REPORT_DATA__", data)
    path.write_text(html, encoding="utf-8")
    return path


def report_payload(result: BacktestResult, title: str, benchmarks: dict[str, str]) -> dict:
    markets = [_market_payload(result, market, benchmarks[market.value]) for market in result.accounts]
    first = min(account.equity.index[0] for account in result.accounts.values())
    last = max(account.equity.index[-1] for account in result.accounts.values())
    return {
        "title": title,
        "subtitle": f"{first.date()} ～ {last.date()}・產生於 {datetime.now():%Y-%m-%d %H:%M}",
        "markets": markets,
    }


def _market_payload(result: BacktestResult, market: Market, benchmark: str) -> dict:
    account = result.accounts[market]
    daily = pd.DataFrame(
        {
            "strategy": account.equity,
            "hold": result.benchmark_equity[market],
            "exposure": account.exposure,
        }
    )
    daily["drawdown_strategy"] = drawdown(daily["strategy"])
    daily["drawdown_hold"] = drawdown(daily["hold"])
    weekly = weekly_sample(daily)
    name, currency = MARKET_NAMES[market]
    return {
        "name": name,
        "currency": currency,
        "benchmark": benchmark,
        "dates": [d.date().isoformat() for d in weekly.index],
        **{column: weekly[column].round(4).tolist() for column in weekly.columns},
        "metrics": result.metrics[market],
        "hold_metrics": result.benchmark_metrics[market],
        "trades": [
            {
                "ticker": t.ticker,
                "entry_date": t.entry_date.isoformat(),
                "exit_date": t.exit_date.isoformat(),
                "shares": t.shares,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "return": t.exit_price / t.entry_price - 1,
                "pnl": t.pnl,
                "holding_days": t.holding_days,
                "exit_reason": t.exit_reason.value,
            }
            for t in account.trades
        ],
    }


def drawdown(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1


def weekly_sample(daily: pd.DataFrame) -> pd.DataFrame:
    """每週一列，日期為該週最後一個交易日；回撤取週內最低、持股比例取平均，其餘取週末值。"""
    weeks = daily.index.to_period("W-FRI")
    rules = {c: "last" for c in daily.columns} | {
        "drawdown_strategy": "min",
        "drawdown_hold": "min",
        "exposure": "mean",
    }
    sampled = daily.groupby(weeks).agg(rules)
    sampled.index = daily.index.to_series().groupby(weeks).last().values
    return sampled


def _clean(value):
    """NaN、inf 轉為 null（JSON 不支援）。"""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value
