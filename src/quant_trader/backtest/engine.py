"""逐日回測：t 日收盤算訊號，t+1 日開盤成交。台股、美股帳戶分開計算。"""

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from quant_trader.backtest.costs import trade_cost
from quant_trader.backtest.dataset import load_dataset
from quant_trader.backtest.metrics import buy_and_hold, summarize
from quant_trader.config import is_etf
from quant_trader.models import Candidate, ExitReason, Market, MarketData, Position, Regime, Side, Trade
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

    def invested(self) -> float:
        return sum(p.market_value for p in self.positions.values())

    def equity(self) -> float:
        return self.cash + self.invested()


@dataclass
class AccountResult:
    equity: pd.Series
    exposure: pd.Series
    trades: list[Trade]
    open_positions: list[Position]


@dataclass
class BacktestResult:
    accounts: dict[Market, AccountResult]
    metrics: dict[Market, dict[str, float]]
    benchmark_equity: dict[Market, pd.Series]
    benchmark_metrics: dict[Market, dict[str, float]]


def run_backtest(settings: dict, universe: dict, start: date, end: date) -> BacktestResult:
    dataset = load_dataset(settings, universe, end)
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
    risk = settings["risk"]
    account = Account(data.market, initial_cash)
    pending_exits: dict[str, ExitReason] = {}
    pending_entries: list[tuple[Candidate, Regime]] = []
    equity, exposure = {}, {}

    for day in data.calendar[(data.calendar >= start) & (data.calendar <= end)]:
        _execute_exits(account, pending_exits, data, day, settings)
        _execute_entries(account, pending_entries, data, day, settings)

        today_regime = data.regime[day]
        pending_exits.update(_review_positions(account, data, day, today_regime, risk))
        pending_entries = _plan_entries(account, pending_exits, data, day, today_regime, settings)

        equity[day] = account.equity()
        exposure[day] = account.invested() / equity[day] if equity[day] > 0 else 0.0

    return AccountResult(
        equity=pd.Series(equity, dtype=float),
        exposure=pd.Series(exposure, dtype=float),
        trades=account.trades,
        open_positions=list(account.positions.values()),
    )


def _execute_exits(
    account: Account, pending: dict[str, ExitReason], data: MarketData, day: pd.Timestamp, settings: dict
) -> None:
    for ticker, reason in list(pending.items()):
        price = data.bars[ticker].at[day, "open"]
        if pd.isna(price):
            continue
        position = account.positions.pop(ticker)
        exit_cost = trade_cost(
            account.market, Side.SELL, price, position.shares, _cost_params(account, settings), is_etf(ticker)
        )
        account.cash += price * position.shares - exit_cost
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
                cost=position.entry_cost + exit_cost,
                holding_days=position.holding_days,
            )
        )
        del pending[ticker]


def _execute_entries(
    account: Account, pending: list[tuple[Candidate, Regime]], data: MarketData, day: pd.Timestamp, settings: dict
) -> None:
    for candidate, signal_regime in pending:
        price = data.bars[candidate.ticker].at[day, "open"]
        if pd.isna(price) or candidate.ticker in account.positions:
            continue
        equity = account.equity()
        stop = initial_stop(price, candidate.atr, settings["risk"])
        room = exposure_cap(signal_regime, settings["regime"]) * equity - account.invested()
        affordable = math.floor(max(0.0, min(account.cash, room)) / (price * (1 + COST_BUFFER)))
        shares = min(position_size(equity, price, stop, settings["risk"]), affordable)
        if shares <= 0:
            continue
        cost = trade_cost(
            account.market, Side.BUY, price, shares, _cost_params(account, settings), is_etf(candidate.ticker)
        )
        account.cash -= price * shares + cost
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
        position.holding_days += 1
        reason = exit_reason(position, bars.loc[:day].tail(risk["trend_break_days"] or 1), risk)
        if reason:
            exits[ticker] = reason
            continue
        position.highest_close = max(position.highest_close, position.last_price)
        position.stop_price = update_stop(position, row["atr"], regime, risk)
    return exits


def _plan_entries(
    account: Account,
    exiting: dict[str, ExitReason],
    data: MarketData,
    day: pd.Timestamp,
    regime: Regime,
    settings: dict,
) -> list[tuple[Candidate, Regime]]:
    if regime is Regime.RISK_OFF:
        return []
    staying = [p for t, p in account.positions.items() if t not in exiting]
    open_count = len(staying)
    chain_counts = Counter(p.chain for p in staying)

    planned = []
    for candidate in select_candidates(data, day, set(account.positions), settings):
        if not has_slot(open_count, chain_counts, candidate.chain, settings["risk"]):
            continue
        planned.append((candidate, regime))
        open_count += 1
        chain_counts[candidate.chain] += 1
    return planned


def _cost_params(account: Account, settings: dict) -> dict:
    return settings["costs"][account.market.value.lower()]
