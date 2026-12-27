import numpy as np
import pandas as pd
import pytest

from quant_trader.data import chips
from quant_trader.forecast.impact import AFTER, HABIT, LIMIT, USUAL, WEEK, chip_signals, effect, estimate, habit_signals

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


def test_unfilled_orders_after_the_close_are_relative_to_the_volume():
    index = pd.bdate_range("2024-01-01", periods=60)
    table = chip_table(index, after_buy=80.0, after_sell=0.0, after_done=0.0)
    table.loc[index[-3:], list(chips.ORDERS)] = [[0, 20, 59], [1500, 0, 0], [np.nan] * 3]
    out = chip_signals(bars(index), table)  # 平常每天成交 2000 張
    assert out.after.iloc[30] == pytest.approx(2) and out.after_share.iloc[30] == pytest.approx(1, abs=0.02)
    assert out.after.iloc[-3] == pytest.approx(-1) and out.after_share.iloc[-3] == pytest.approx(-0.25)
    assert out.after.iloc[-2] == AFTER and np.isnan(out.after.iloc[-1])
    assert out.after_week.iloc[-2] == pytest.approx((2 * 3 - 1 + AFTER) / WEEK)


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


def test_sources_are_combined_by_day(monkeypatch):
    rows = pd.DataFrame(
        [
            ("2014-11-28", "Foreign_Investor", 500, 200), ("2014-11-28", "Investment_Trust", 0, 70), ("2014-11-28", "Dealer", 90, 40),
            ("2014-12-01", "Foreign_Investor", 100, 0), ("2014-12-01", "Dealer_self", 10, 30), ("2014-12-01", "Dealer_Hedging", 50, 0),
        ], columns=["date", "name", "buy", "sell"],
    )  # fmt: skip
    assert chips.net_bought(rows).to_numpy().tolist() == [[300, -70, 50], [100, 0, 30]]
    held = pd.DataFrame(dict(date=["2014-11-28"], MarginPurchaseTodayBalance=[7], ShortSaleTodayBalance=[2]))
    assert chips.picked(held, chips.BALANCES).to_numpy().tolist() == [[7, 2]]
    assert chips.net_bought(rows.iloc[:0]).empty and chips.picked(held.iloc[:0], chips.BALANCES).empty
    ordered = pd.DataFrame(dict(date=["2014-12-01"], unfilled_buy_volume=[4], unfilled_sell_volume=[1], volume=[9], price=[115.0]))
    tables = dict(BuySell=rows, ShortSale=held, FixedPriceTrading=ordered)
    monkeypatch.setattr(chips, "finmind", lambda dataset, **_: next(t for name, t in tables.items() if dataset.endswith(name)))
    out = chips.fetch_chips("2330.TW")
    assert list(out) == list(chips.NOTHING) and len(out) == 2
    assert out.fillna(-1).to_numpy().tolist() == [[300, -70, 50, 7, 2, -1, -1, -1, -1], [100, 0, 30, -1, -1, 4, 1, 9, 115]]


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


def test_files_without_the_new_columns_are_downloaded_again(tmp_path, monkeypatch):
    monkeypatch.setattr(chips, "CACHE", tmp_path)
    days, asked = pd.bdate_range("2026-11-02", periods=30, name="date"), []
    monkeypatch.setattr(chips, "fetch_chips", lambda _, since: asked.append(str(since)) or chip_table(days, foreign=1.0))
    old = chips.path_of("2330.TW")
    old.parent.mkdir(parents=True)
    chip_table(days, foreign=1.0).drop(columns="price").to_parquet(old)
    chips.update_chips("2330.TW")
    assert asked == [chips.SINCE] and chips.chips_for("2330.TW").columns.equals(chips.NOTHING.columns)
