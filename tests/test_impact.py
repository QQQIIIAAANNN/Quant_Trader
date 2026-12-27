import numpy as np
import pandas as pd
import pytest

from quant_trader.data import chips
from quant_trader.forecast.impact import HABIT, LIMIT, USUAL, WEEK, chip_signals, effect, estimate, habit_signals

DAYS, STOCKS = 300, 80


@pytest.fixture
def pool():
    """每天 80 檔：第一個訊號每多 1，隔天多漲 0.02；另有大盤共同的漲跌與各自的雜訊。"""
    rng = np.random.default_rng(0)
    day = np.repeat(np.arange(DAYS), STOCKS)
    signal = rng.normal(0, 1, (len(day), 2)) + [3, 0]
    moves = 0.02 * signal[:, 0] + rng.normal(0, 0.1, DAYS)[day] + rng.normal(0, 0.05, len(day))
    return signal, moves[:, None], day, np.ones(len(day), bool)


def chip_table(index, **columns):
    return pd.DataFrame(columns, index).reindex(columns=chips.NOTHING.columns).astype(float)


def bars(index):
    return pd.DataFrame(dict(volume=2e6), index)


def test_shared_effect_is_found_and_measured_from_the_usual_level(pool):
    out, latest = estimate(*pool)
    assert latest["weights"][:, 0] == pytest.approx([0.02, 0], abs=0.003) and latest["center"] == pytest.approx([3, 0], abs=0.1)
    assert abs(out[STOCKS * 200 :].mean()) < 0.002  # 平均水準不會變成固定的漲跌預期
    assert effect(np.array([3.0, 0.0]), **latest) == pytest.approx(0, abs=0.002)
    assert effect(np.array([np.nan, np.nan]), **latest) == 0


def test_estimates_use_only_the_past_and_the_main_stocks(pool):
    signal, moves, day, core = pool
    changed = np.where(day[:, None] >= 200, LIMIT * signal[:, :1], moves)
    before, after = (estimate(signal, y, day, core)[0] for y in (moves, changed))
    np.testing.assert_array_equal(before[day <= 200], after[day <= 200])
    assert not np.allclose(before[day > 200], after[day > 200])
    others = np.arange(len(day)) % 2 == 0
    noisy = np.where(others[:, None], moves, np.nan)
    np.testing.assert_allclose(estimate(signal, noisy, day, others)[0], estimate(signal, np.where(others[:, None], moves, 9), day, others)[0])


def test_chips_are_relative_to_their_usual_size():
    index = pd.bdate_range("2024-01-01", periods=USUAL + 40)
    steps = np.r_[np.full(len(index) - 1, 50.0), 150.0]
    table = chip_table(index, foreign=1e6, trust=1e3, dealer=0.0, margin=1e4 + steps.cumsum(), short=0.0)
    table.iloc[-1, :3] *= 3
    out = chip_signals(bars(index), table)
    assert out.iloc[:19].drop(columns="margin_level").isna().all().all()
    np.testing.assert_allclose(out.iloc[30, :5], [1, 1, 0, 1, 0])
    last = out.iloc[-1]
    assert last.foreign == pytest.approx(last.trust) == pytest.approx(last.margin, rel=0.02) and last.foreign > 2.5
    assert last.foreign_week == pytest.approx((last.foreign + WEEK - 1) / WEEK)
    assert last.margin_level == pytest.approx(np.log((table.margin.iloc[-1] + 1) / 2000))
    recent = chip_signals(bars(index), table.iloc[-USUAL - WEEK - 1 :])  # 預測時只抓最近的
    np.testing.assert_allclose(recent.iloc[-1], last)


def test_unpublished_chips_have_no_effect():
    index = pd.bdate_range("2024-01-01", periods=USUAL)
    table = chip_table(index, foreign=1e6, trust=1e3, dealer=1.0, margin=1e4, short=1.0)
    for known in (table.iloc[:-1], chips.NOTHING):
        assert chip_signals(bars(index), known).iloc[-1].isna().all()


def test_habit_is_what_recent_days_had_in_common():
    index = pd.bdate_range("2024-01-01", periods=200)
    close = pd.Series(100.0, index)
    frame = pd.DataFrame(dict(open=close * 1.01, close=close, segment=0), index)  # 每天跳空 1%，再跌回來
    x = pd.DataFrame(dict(vol20=np.log(0.02), expected_gap=0.1, quote_gap=0.1), index)
    out, scale = habit_signals(frame, x), (2 * HABIT / np.log(2)) ** 0.5
    move = np.log(1.01) / 0.02
    np.testing.assert_allclose(out.iloc[-1], [scale * (move - 0.2), -scale * move], rtol=0.01)
    later = frame.assign(open=frame.open.where(index < index[150], 105.0))
    changed = habit_signals(later, x)
    pd.testing.assert_frame_equal(out[:150], changed[:150])
    assert changed.habit_gap.iloc[150] > out.habit_gap.iloc[150]


def test_sources_are_combined_by_day():
    rows = pd.DataFrame(
        [
            ("2014-11-28", "Foreign_Investor", 500, 200), ("2014-11-28", "Investment_Trust", 0, 70), ("2014-11-28", "Dealer", 90, 40),
            ("2014-12-01", "Foreign_Investor", 100, 0), ("2014-12-01", "Dealer_self", 10, 30), ("2014-12-01", "Dealer_Hedging", 50, 0),
        ], columns=["date", "name", "buy", "sell"],
    )  # fmt: skip
    assert chips.net_bought(rows).to_numpy().tolist() == [[300, -70, 50], [100, 0, 30]]
    held = pd.DataFrame(dict(date=["2014-11-28"], MarginPurchaseTodayBalance=[7], ShortSaleTodayBalance=[2]))
    assert chips.balances(held).to_numpy().tolist() == [[7, 2]]
    assert chips.net_bought(rows.iloc[:0]).empty and chips.balances(held.iloc[:0]).empty


def test_updates_download_only_recent_days(tmp_path, monkeypatch):
    monkeypatch.setattr(chips, "CACHE", tmp_path)
    days, asked = pd.bdate_range("2026-11-02", periods=30, name="date"), []

    def fetch(_, since):
        asked.append(str(since))
        return chip_table(days, foreign=1.0, margin=5.0)[str(since) :]

    monkeypatch.setattr(chips, "fetch_chips", fetch)
    chips.update_chips("2330.TW")
    chips.update_chips("2330.TW")  # 剛更新過，不重抓
    assert asked == [chips.SINCE] and chips.chips_for("2330.TW").index.equals(days)
    monkeypatch.setattr(chips, "END", pd.Timestamp("2100-01-01").date())
    chips.chips_for("2330.TW").iloc[:-3].assign(margin=np.nan).to_parquet(chips.path_of("2330.TW"))
    chips.update_chips("2330.TW")
    saved = chips.chips_for("2330.TW")
    assert asked[-1] > "2026-11-20" and saved.index.equals(days) and saved.margin[asked[-1] :].eq(5).all()
    assert chips.chips_for("AAPL").empty
