"""模擬交易：帳戶狀態存成 JSON，每次執行從上次處理的交易日接著跑到最新已收盤的交易日。

與回測共用 backtest.engine.step_day，規則完全一致。
"""

import json
from dataclasses import asdict, fields, is_dataclass
from datetime import date, datetime, time, timedelta
from enum import Enum
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from quant_trader.backtest.engine import Account, BacktestResult, account_result, step_day
from quant_trader.backtest.metrics import buy_and_hold, summarize
from quant_trader.models import ExitReason, Fill, Market, MarketData, PlannedEntry, Position, Snapshot, Trade

SESSION_CLOSE = {
    Market.TW: (ZoneInfo("Asia/Taipei"), time(13, 30)),
    Market.US: (ZoneInfo("America/New_York"), time(16, 0)),
}


def closed_calendar(calendar: pd.DatetimeIndex, market: Market, now: datetime) -> pd.DatetimeIndex:
    """排除尚未收盤的交易日（Yahoo 盤中會回傳未完成的當日 K 線）。now 需帶時區。"""
    zone, close = SESSION_CLOSE[market]
    local = now.astimezone(zone)
    last_closed = local.date() if local.time() >= close else local.date() - timedelta(days=1)
    return calendar[calendar <= pd.Timestamp(last_closed)]


def run_paper(account: Account, data: MarketData, settings: dict, now: datetime, start: date | None = None) -> list[Fill]:
    """首次執行：從 start（預設最新已收盤日）開始；之後：從 last_day 的下一個交易日接著跑。"""
    calendar = closed_calendar(data.calendar, data.market, now)
    if account.last_day:
        days = calendar[calendar > pd.Timestamp(account.last_day)]
    elif start:
        days = calendar[calendar >= pd.Timestamp(start)]
    else:
        days = calendar[-1:]

    fills = []
    for day in days:
        fills += step_day(account, data, day, settings)
    return fills


def paper_result(accounts: dict[Market, Account], dataset: dict[Market, MarketData]) -> BacktestResult:
    """把模擬帳戶整理成與回測相同的結果格式（供 HTML 報表使用），基準為同期間買進持有。"""
    result = BacktestResult({}, {}, {}, {})
    for market, account in accounts.items():
        if not account.history:
            continue
        summary = account_result(account)
        initial = account.history[0].equity
        benchmark = dataset[market].benchmark.loc[summary.equity.index[0] : summary.equity.index[-1]]
        hold = buy_and_hold(benchmark, initial)
        result.accounts[market] = summary
        result.metrics[market] = summarize(summary.equity, summary.trades, summary.exposure)
        result.benchmark_equity[market] = hold
        result.benchmark_metrics[market] = summarize(hold, [])
    return result


def describe_account(account: Account, fills: list[Fill], data: MarketData) -> str:
    """終端摘要：本次成交、持倉、次日開盤待執行訂單。"""
    day = pd.Timestamp(account.last_day) if account.last_day else None
    regime = data.regime[day].value if day is not None else "-"
    lines = [
        f"\n[{account.market.value}] 處理至 {account.last_day}（{regime}）"
        f" 淨值 {account.equity():,.0f}  現金 {account.cash:,.0f}  持股 {account.exposure():.0%}"
    ]
    lines += [f"  成交 {f.day} {f.side.value} {f.ticker} {f.shares} 股 @ {f.price:.2f}（{f.reason}）" for f in fills]
    lines += [
        f"  持有 {p.ticker} {p.shares} 股 成本 {p.entry_price:.2f} 現價 {p.last_price:.2f} 停損 {p.stop_price:.2f}"
        for p in account.positions.values()
    ]
    lines += [f"  明日開盤賣出 {t}（{r.value}）" for t, r in account.pending_exits.items()]
    lines += [f"  明日開盤買進 {e.candidate.ticker}（{e.candidate.setup.value}）" for e in account.pending_entries]
    return "\n".join(lines)


def load_account(path: Path, market: Market, initial_cash: float) -> Account:
    if not path.exists():
        return Account(market, initial_cash)
    raw = json.loads(path.read_text(encoding="utf-8"))
    return Account(
        market=Market(raw["market"]),
        cash=raw["cash"],
        positions={t: _build(Position, p) for t, p in raw["positions"].items()},
        trades=[_build(Trade, t) for t in raw["trades"]],
        fills=[_build(Fill, f) for f in raw["fills"]],
        pending_exits={t: ExitReason(r) for t, r in raw["pending_exits"].items()},
        pending_entries=[_build(PlannedEntry, e) for e in raw["pending_entries"]],
        history=[_build(Snapshot, h) for h in raw.get("history", [])],
        last_day=date.fromisoformat(raw["last_day"]) if raw["last_day"] else None,
    )


def save_account(account: Account, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(asdict(account), ensure_ascii=False, indent=2, default=str)
    path.write_text(text, encoding="utf-8")


def _build(cls, data: dict):
    """依 dataclass 欄位型別還原巢狀 dataclass、Enum、date。"""
    return cls(**{f.name: _convert(f.type, data[f.name]) for f in fields(cls) if f.name in data})


def _convert(field_type, value):
    if value is None:
        return None
    if is_dataclass(field_type):
        return _build(field_type, value)
    if isinstance(field_type, type) and issubclass(field_type, Enum):
        return field_type(value)
    if field_type is date:
        return date.fromisoformat(value)
    return value
