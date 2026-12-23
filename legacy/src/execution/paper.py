"""模擬交易：帳戶狀態存成 JSON，每次執行從上次處理的交易日接著跑到最新已收盤的交易日。

與回測共用 backtest.engine.step_day，規則完全一致。
"""

import json
import math
from dataclasses import asdict, fields, is_dataclass, replace
from datetime import date, datetime, timedelta
from enum import Enum
from pathlib import Path

import pandas as pd

from quant_trader.backtest.engine import Account, BacktestResult, account_result, step_day
from quant_trader.backtest.metrics import buy_and_hold, summarize
from quant_trader.signals.prices import PRICE_TOLERANCE
from quant_trader.models import (
    SESSION_CLOSE,
    ExitReason,
    Fill,
    Market,
    MarketData,
    PlannedEntry,
    Position,
    Snapshot,
    Trade,
)


def closed_calendar(calendar: pd.DatetimeIndex, market: Market, now: datetime) -> pd.DatetimeIndex:
    """排除尚未收盤的交易日（Yahoo 盤中會回傳未完成的當日 K 線）。now 需帶時區。"""
    zone, close = SESSION_CLOSE[market]
    local = now.astimezone(zone)
    last_closed = local.date() if local.time() >= close else local.date() - timedelta(days=1)
    return calendar[calendar <= pd.Timestamp(last_closed)]


def _price_factor(data: MarketData, ticker: str, day: date, old: float) -> float:
    """比對同一交易日新舊還原價，不把隔夜跳空當成拆股。"""
    price = data.bars[ticker]["close"].get(pd.Timestamp(day), math.nan)
    if not all(math.isfinite(x) and x > 0 for x in (price, old)):
        raise ValueError(f"{ticker} 缺少 {day} 還原價，暫停更新模擬帳戶")
    ratio = float(price / old)
    return 1.0 if math.isclose(ratio, 1.0, rel_tol=PRICE_TOLERANCE) else ratio


def _rebase(account: Account, data: MarketData) -> None:
    """調整持倉及待買 ATR 至本次下載的價格基準。保留歷史成交原貌。"""
    positions = {}
    for ticker, p in account.positions.items():
        factor = _price_factor(data, ticker, p.last_price_day or account.last_day, p.last_price)
        positions[ticker] = p if factor == 1 else replace(
            p, shares=p.shares / factor, entry_price=p.entry_price * factor,
            initial_stop=p.initial_stop * factor, stop_price=p.stop_price * factor,
            highest_close=p.highest_close * factor, last_price=p.last_price * factor,
        )
    entries = []
    for order in account.pending_entries:
        c = order.candidate
        if order.reference_close is None:  # 舊版存檔
            atr = data.bars[c.ticker].at[pd.Timestamp(account.last_day), "atr"]
        else:
            atr = c.atr * _price_factor(data, c.ticker, account.last_day, order.reference_close)
        if not math.isfinite(atr) or atr <= 0:
            raise ValueError(f"{c.ticker} 無有效 ATR，暫停更新模擬帳戶")
        entries.append(replace(order, candidate=replace(c, atr=float(atr))))
    account.positions = positions
    account.pending_entries = entries


def run_paper(account: Account, data: MarketData, settings: dict, now: datetime, start: date | None = None) -> list[Fill]:
    """首次執行：從 start（預設最新已收盤日）開始；之後：從 last_day 的下一個交易日接著跑。"""
    calendar = closed_calendar(data.calendar, data.market, now)
    if account.last_day:
        days = calendar[calendar > pd.Timestamp(account.last_day)]
    elif start:
        days = calendar[calendar >= pd.Timestamp(start)]
    else:
        days = calendar[-1:]

    if account.last_day and len(days):
        _rebase(account, data)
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
        f"  持有 {p.ticker} {p.shares:.6f} 還原股 成本 {p.entry_price:.2f} 現價 {p.last_price:.2f} 停損 {p.stop_price:.2f}"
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
    if field_type in (date, date | None):
        return date.fromisoformat(value)
    return value
