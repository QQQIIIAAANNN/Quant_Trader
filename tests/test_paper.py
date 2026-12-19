from dataclasses import replace
from datetime import datetime, timezone

import pandas as pd

from quant_trader.backtest.engine import simulate
from quant_trader.execution.paper import closed_calendar, load_account, run_paper, save_account
from quant_trader.models import Market

FAR_FUTURE = datetime(2100, 1, 1, tzinfo=timezone.utc)


def test_closed_calendar_excludes_unfinished_session():
    calendar = pd.to_datetime(["2026-12-09", "2026-12-10"])
    before_close = datetime(2026, 12, 10, 4, 0, tzinfo=timezone.utc)  # 台北 12:00
    after_close = datetime(2026, 12, 10, 6, 0, tzinfo=timezone.utc)  # 台北 14:00
    assert closed_calendar(calendar, Market.TW, before_close)[-1] == pd.Timestamp("2026-12-09")
    assert closed_calendar(calendar, Market.TW, after_close)[-1] == pd.Timestamp("2026-12-10")
    assert closed_calendar(calendar, Market.US, after_close)[-1] == pd.Timestamp("2026-12-09")  # 紐約仍是 12/10 凌晨


def test_paper_in_chunks_matches_backtest(synthetic_data, tmp_path):
    dataset, settings = synthetic_data
    data = dataset[Market.US]
    start, middle = data.calendar[210], data.calendar[350]
    expected = simulate(data, settings, start, data.calendar[-1], 100_000).fills

    path = tmp_path / "us.json"
    first = load_account(path, Market.US, 100_000)
    fills = run_paper(first, _until(data, middle), settings, FAR_FUTURE, start.date())
    save_account(first, path)

    resumed = load_account(path, Market.US, 100_000)
    fills += run_paper(resumed, data, settings, FAR_FUTURE)

    assert expected
    assert fills == expected
    assert resumed.last_day == data.calendar[-1].date()


def _until(data, day):
    """只看得到 day 以前的資料（模擬當時的執行環境）。"""
    return replace(data, calendar=data.calendar[data.calendar <= day])


def test_rebase_preserves_value_and_real_gap(synthetic_data, tmp_path):
    from quant_trader.models import Position, Regime

    dataset, settings = synthetic_data
    data = dataset[Market.US]
    before, after = data.calendar[-2:]
    data.regime.at[after] = Regime.RISK_OFF
    bars = data.bars["SPY"]
    path = tmp_path / "us.json"
    for factor in (0.5, 2, 0.98, 1):
        account = load_account(tmp_path / "empty", Market.US, 0)
        account.last_day = before.date()
        account.positions["SPY"] = Position("SPY", Market.US, 100, before.date(), 100, 1, 90, 90, 100, 100)
        bars.at[before, "close"] = 100 * factor
        bars.at[after, "close"] = (80 if factor == 1 else 100) * factor
        bars.at[after, "atr"] = 10 * factor
        run_paper(account, data, settings, FAR_FUTURE)
        save_account(account, path)
        resumed = load_account(path, Market.US, 0)
        run_paper(resumed, data, settings, FAR_FUTURE)
        p = resumed.positions["SPY"]
        assert p.shares == 100 / factor
        assert p.entry_price == 100 * factor and p.initial_stop == 90 * factor
        assert p.last_price_day == after.date()
        assert resumed.equity() == (8000 if factor == 1 else 10000)
        assert bool(resumed.pending_exits) == (factor == 1)


def test_missing_anchor_and_pending_atr(synthetic_data, tmp_path):
    import pytest
    from quant_trader.models import Candidate, PlannedEntry, Setup, Regime

    dataset, settings = synthetic_data
    data = dataset[Market.US]
    before, after = data.calendar[-2:]
    bars = data.bars["SPY"]
    account = load_account(tmp_path / "empty", Market.US, 100000)
    account.last_day = before.date()
    c = Candidate("SPY", Market.US, Setup.TREND, 1, 4)
    account.pending_entries = [PlannedEntry(c, Regime.RISK_ON, 100)]
    bars.at[before, "close"] = float("nan")
    with pytest.raises(ValueError, match="還原價"):
        run_paper(account, data, settings, FAR_FUTURE)
    assert account.last_day == before.date()
    bars.at[before, "close"] = 50
    bars.loc[after, ["open", "close"]] = 50
    run_paper(account, data, settings, FAR_FUTURE)
    assert account.positions["SPY"].initial_stop == 50 - 2 * settings["risk"]["initial_stop_atr"]
