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
