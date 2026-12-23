import numpy as np
import pandas as pd
import pytest

from quant_trader.execution import paper_rank
from quant_trader.strategy import ranking

COSTS = {"us": {"commission": 0.0, "slippage": 0.0}}


def _closes(days, **prices):
    return {s: pd.Series(p, index=days, dtype=float) for s, p in prices.items()}


def test_month_end_uses_exchange_calendar():
    assert paper_rank.is_month_end(pd.Timestamp("2026-11-30"), "US")
    assert not paper_rank.is_month_end(pd.Timestamp("2026-11-27"), "US")
    assert paper_rank.is_month_end(pd.Timestamp("2026-07-31"), "TW")


def test_signal_at_month_end_trades_next_close():
    days = paper_rank.sessions("US", pd.Timestamp("2026-11-25"), pd.Timestamp("2026-12-03"))
    closes = _closes(days, A=np.linspace(10, 12, len(days)), SPY=[100.0] * len(days))
    cfg = {"costs": COSTS, "capital": {"us": 1000}}
    account = paper_rank.new_account(cfg, "US")
    calls = []

    def choose(day):
        calls.append(day)
        return ["A"]

    paper_rank.advance(account, cfg, "US", days, closes, choose)
    assert calls == [pd.Timestamp("2026-11-30")]
    first = account["fills"][0]
    assert first["day"] == "2026-12-01" and first["symbol"] == "A"
    assert first["shares"] == int(1000 // closes["A"]["2026-12-01"])
    last = account["history"][-1]
    assert last["equity"] == pytest.approx(account["cash"] + first["shares"] * closes["A"].iloc[-1])
    assert last["benchmark"] == pytest.approx(1000)


def test_rebalance_sells_dropped_names_first():
    day = pd.Timestamp("2026-12-01")
    closes = _closes(pd.DatetimeIndex([day]), A=[10.0], B=[20.0])
    account = dict(cash=0.0, holdings={"A": dict(symbol="A", shares=100, mark=10.0)}, fills=[])
    paper_rank.rebalance(account, ["B"], closes, day, "US", COSTS["us"])
    assert list(account["holdings"]) == ["B"] and account["holdings"]["B"]["shares"] == 50
    assert [f["side"] for f in account["fills"]] == ["SELL", "BUY"]


def test_rebase_keeps_value_after_dividend_adjustment():
    holding = dict(symbol="A", shares=100, mark=10.0, mark_date="2026-12-01")
    adjusted = _closes(pd.DatetimeIndex([pd.Timestamp("2026-12-01")]), A=[9.5])
    paper_rank.rebase(holding, adjusted)
    assert holding["shares"] * holding["mark"] == pytest.approx(1000)


def test_missing_revenue_stops_selection(monkeypatch, tmp_path):
    calls = []

    def fail(market, symbol, kind):
        calls.append(symbol)
        raise ValueError("來源無資料")

    monkeypatch.setattr(paper_rank.fundamentals, "ROOT", tmp_path)
    monkeypatch.setattr(paper_rank.fundamentals, "refresh", fail)
    with pytest.raises(ValueError, match="停止選股"):
        paper_rank.update_fundamentals([str(n) for n in range(20)], {"MonthRevenue"}, force=False)
    assert len(calls) == 3  # 超過一成立刻停止


def test_missing_prices_stop_selection(monkeypatch):
    monkeypatch.setattr(paper_rank, "load_bars", lambda symbols, start, end: {})
    with pytest.raises(ValueError, match="檔股價"):
        paper_rank.select("US", {"indicators": {"US": ["mom_12_1"]}}, pd.Timestamp("2026-11-30"), {"A": "x"})


def test_days_without_benchmark_price_wait():
    days = pd.DatetimeIndex(["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23"])
    benchmark = pd.Series([90.0, np.nan, 87.7], index=days[[0, 2, 3]])
    assert list(paper_rank.ready_days(days, benchmark)) == [days[0]]
    assert not len(paper_rank.ready_days(days[1:], benchmark))


def test_combine_ignores_missing_indicator():
    day = pd.DatetimeIndex([pd.Timestamp("2026-11-30")])
    mask = pd.DataFrame(True, index=day, columns=list("ABC"))
    momentum = pd.DataFrame([[3.0, 2.0, 1.0]], index=day, columns=list("ABC"))
    revenue = pd.DataFrame([[np.nan, 1.0, 2.0]], index=day, columns=list("ABC"))
    score = ranking.combine([momentum, revenue], mask)
    assert score.loc[day[0], "A"] == 1.0  # 只有動能，排第一
    assert ranking.pick(score, mask, day[0], 2) == ["A", "C"]
