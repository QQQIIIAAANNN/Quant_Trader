"""逐日交易流程：t 日收盤算訊號，t+1 日開盤成交。台股、美股帳戶分開計算。

回測（simulate）與模擬交易（execution.paper）共用 step_day。
"""

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from quant_trader.backtest.costs import trade_cost
from quant_trader.backtest.dataset import load_dataset, snapshot_end
from quant_trader.backtest.metrics import buy_and_hold, summarize
from quant_trader.config import is_etf
from quant_trader.models import (
    ExitReason,
    Fill,
    Market,
    MarketData,
    PlannedEntry,
    Position,
    Regime,
    Side,
    Snapshot,
    Trade,
)
from quant_trader.signals.regime import exposure_cap
from quant_trader.strategy.rules import exit_reason, initial_stop, update_stop
from quant_trader.strategy.selection import select_candidates
from quant_trader.strategy.sizing import has_slot, position_size

# 買進時預留的成本比例，避免手續費與滑價讓現金變負
COST_BUFFER = 0.01


@dataclass
class Account:
    market: Market
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)
    trades: list[Trade] = field(default_factory=list)
    fills: list[Fill] = field(default_factory=list)
    pending_exits: dict[str, ExitReason] = field(default_factory=dict)
    pending_entries: list[PlannedEntry] = field(default_factory=list)
    history: list[Snapshot] = field(default_factory=list)
    last_day: date | None = None

    def invested(self) -> float:
        return sum(p.market_value for p in self.positions.values())

    def equity(self) -> float:
        return self.cash + self.invested()

    def exposure(self) -> float:
        equity = self.equity()
        return self.invested() / equity if equity > 0 else 0.0

    def equity_curve(self) -> pd.Series:
        return pd.Series({pd.Timestamp(s.day): s.equity for s in self.history}, dtype=float)

    def exposure_curve(self) -> pd.Series:
        return pd.Series({pd.Timestamp(s.day): s.exposure for s in self.history}, dtype=float)


@dataclass
class AccountResult:
    equity: pd.Series
    exposure: pd.Series
    trades: list[Trade]
    fills: list[Fill]
    open_positions: list[Position]


@dataclass
class BacktestResult:
    accounts: dict[Market, AccountResult]
    metrics: dict[Market, dict[str, float]]
    benchmark_equity: dict[Market, pd.Series]
    benchmark_metrics: dict[Market, dict[str, float]]


def run_backtest(settings: dict, universe: dict, start: date, end: date) -> BacktestResult:
    dataset = load_dataset(settings, universe, snapshot_end(settings))
    result = BacktestResult({}, {}, {}, {})
    for market, data in dataset.items():
        initial = settings["capital"][market.value.lower()]["initial"]
        account = simulate(data, settings, pd.Timestamp(start), pd.Timestamp(end), initial)
        benchmark = buy_and_hold(data.benchmark.loc[account.equity.index[0] : account.equity.index[-1]], initial)
        result.accounts[market] = account
        result.metrics[market] = summarize(account.equity, account.trades, account.exposure)
        result.benchmark_equity[market] = benchmark
        result.benchmark_metrics[market] = summarize(benchmark, [])
    return result


def simulate(
    data: MarketData, settings: dict, start: pd.Timestamp, end: pd.Timestamp, initial_cash: float
) -> AccountResult:
    """帳戶從 start 與 first_listed_day 較晚者開始，基準也從同一天起算。"""
    account = Account(data.market, initial_cash)
    start = max(start, first_listed_day(data))
    for day in data.calendar[(data.calendar >= start) & (data.calendar <= end)]:
        step_day(account, data, day, settings)
    return account_result(account)


def first_listed_day(data: MarketData) -> pd.Timestamp:
    """最早有標的收盤價的交易日。

    例：Yahoo 的 0050.TW 從 2009 年才有資料，台股帳戶不能從 2007 年開始空手計算績效。
    不以指標齊備日起算，掃描不同均線長度時期間才會一致（暖身期以空手計）。
    """
    listed = [bars["close"].first_valid_index() for bars in data.bars.values()]
    listed = [day for day in listed if day is not None]
    return min(listed) if listed else data.calendar[-1]


def account_result(account: Account) -> AccountResult:
    return AccountResult(
        equity=account.equity_curve(),
        exposure=account.exposure_curve(),
        trades=account.trades,
        fills=account.fills,
        open_positions=list(account.positions.values()),
    )


def step_day(account: Account, data: MarketData, day: pd.Timestamp, settings: dict) -> list[Fill]:
    """單日流程：開盤執行前一日排定的賣出與買進 → 收盤檢查持倉 → 排定次日訂單。回傳當日成交。"""
    if settings.get("data", {}).get("panel_dir"):
        for ticker in account.positions:
            quotes = data.bars[ticker]
            if "price_break" in quotes and quotes.at[day, "price_break"]:
                raise ValueError(f"{ticker} 在持有期間 {day.date()} 行情斷裂，須先核對公司行動")
    filled_before = len(account.fills)
    _execute_exits(account, data, day, settings)
    _execute_entries(account, data, day, settings)

    regime = data.regime[day]
    account.pending_exits.update(_review_positions(account, data, day, regime, settings["risk"]))
    account.pending_entries = _plan_entries(account, data, day, regime, settings)
    account.last_day = day.date()
    account.history.append(Snapshot(day.date(), account.equity(), account.exposure()))
    return account.fills[filled_before:]


def _opening_price(bars: pd.DataFrame, day: pd.Timestamp) -> float | None:
    """成交量只判定當日是否有成交，不能用它排序或設定開盤下單量。"""
    price = bars.at[day, "open"]
    volume = bars.at[day, "volume"]
    if not (0 < price < math.inf and 0 < volume < math.inf):
        return None
    return float(price)


def _execute_exits(account: Account, data: MarketData, day: pd.Timestamp, settings: dict) -> None:
    for ticker, reason in list(account.pending_exits.items()):
        price = _opening_price(data.bars[ticker], day)
        if price is None:
            continue
        position = account.positions.pop(ticker)
        cost = trade_cost(account.market, Side.SELL, price, position.shares, _cost_params(account, settings), is_etf(ticker))
        account.cash += price * position.shares - cost
        account.fills.append(Fill(day.date(), ticker, Side.SELL, position.shares, float(price), cost, reason.value))
        account.trades.append(
            Trade(
                ticker=ticker,
                market=account.market,
                shares=position.shares,
                entry_date=position.entry_date,
                entry_price=position.entry_price,
                exit_date=day.date(),
                exit_price=float(price),
                exit_reason=reason,
                cost=position.entry_cost + cost,
                holding_days=position.holding_days,
            )
        )
        del account.pending_exits[ticker]


def _execute_entries(account: Account, data: MarketData, day: pd.Timestamp, settings: dict) -> None:
    if not account.pending_entries:
        return
    # 停牌時前一晚排定的賣單未必成交，依實際剩餘持倉再檢查一次。
    counts = Counter(p.chain for p in account.positions.values())
    for planned in account.pending_entries:
        candidate = planned.candidate
        if not has_slot(len(account.positions), counts, candidate.chain, settings["risk"]):
            continue
        price = _opening_price(data.bars[candidate.ticker], day)
        if price is None or candidate.ticker in account.positions:
            continue
        equity = account.equity()
        stop = initial_stop(price, candidate.atr, settings["risk"])
        room = exposure_cap(planned.regime, settings["regime"]) * equity - account.invested()
        affordable = math.floor(max(0.0, min(account.cash, room)) / (price * (1 + COST_BUFFER)))
        shares = min(position_size(equity, price, stop, settings["risk"]), affordable)
        while shares > 0:
            cost = trade_cost(account.market, Side.BUY, price, shares, _cost_params(account, settings))
            excess = price * shares + cost - min(account.cash, room)
            if excess <= 0:
                break
            shares -= math.ceil(excess / price)
        if shares <= 0:
            continue
        account.cash -= price * shares + cost
        counts[candidate.chain] += 1
        account.fills.append(Fill(day.date(), candidate.ticker, Side.BUY, shares, float(price), cost, candidate.setup.value))
        account.positions[candidate.ticker] = Position(
            ticker=candidate.ticker,
            market=account.market,
            shares=shares,
            entry_date=day.date(),
            entry_price=float(price),
            entry_cost=cost,
            initial_stop=stop,
            stop_price=stop,
            highest_close=float(price),
            last_price=float(price),
            chain=candidate.chain,
        )
    account.pending_entries = []


def _review_positions(
    account: Account, data: MarketData, day: pd.Timestamp, regime: Regime, risk: dict
) -> dict[str, ExitReason]:
    """收盤後：更新市值與持有天數 → 判斷出場 → 未出場者上調停損。"""
    exits = {}
    for ticker, position in account.positions.items():
        bars = data.bars[ticker]
        row = bars.loc[day]
        if pd.isna(row["close"]):
            continue
        position.last_price = float(row["close"])
        position.last_price_day = day.date()
        position.holding_days += 1
        if ticker in account.pending_exits:  # 缺開盤可依收盤估值，保留原賣單
            continue
        reason = exit_reason(position, bars.loc[:day].tail(risk["trend_break_days"] or 1), risk)
        if reason:
            exits[ticker] = reason
            continue
        position.highest_close = max(position.highest_close, position.last_price)
        position.stop_price = update_stop(position, row["atr"], regime, risk)
    return exits


def _plan_entries(
    account: Account, data: MarketData, day: pd.Timestamp, regime: Regime, settings: dict
) -> list[PlannedEntry]:
    if regime is Regime.RISK_OFF:
        return []
    staying = [p for t, p in account.positions.items() if t not in account.pending_exits]
    open_count = len(staying)
    chain_counts = Counter(p.chain for p in staying)

    planned = []
    for candidate in select_candidates(data, day, set(account.positions), settings):
        if not has_slot(open_count, chain_counts, candidate.chain, settings["risk"]):
            continue
        close = float(data.bars[candidate.ticker].at[day, "close"])
        planned.append(PlannedEntry(candidate, regime, close))
        open_count += 1
        chain_counts[candidate.chain] += 1
    return planned


def _cost_params(account: Account, settings: dict) -> dict:
    return settings["costs"][account.market.value.lower()]
