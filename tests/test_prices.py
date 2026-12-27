import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from quant_trader.forecast.panel import TARGETS, actual_price  # noqa: E402
from quant_trader.forecast.prices import DAYS, limits, on_step, tradable  # noqa: E402

DAY = np.datetime64("2026-12-24")


def forecast(close, moves, day=DAY, vol=0.02, fund=False):
    """一檔股票：每個目標的分位數都是同樣的對數漲跌，回傳調整後的價格 [目標, 分位數]。"""
    unit = vol * np.sqrt(DAYS)
    quantiles = np.broadcast_to(np.asarray(moves) / unit, (1, len(TARGETS), len(moves)))
    out = tradable(quantiles, np.array([close]), np.array([vol]), np.array([day]), fund)[0]
    return close * np.exp(out * unit)


@pytest.mark.parametrize("price, expected", [(9.876, 9.88), (33.33, 33.35), (61.04, 61.0), (244.8, 245), (633.4, 633), (2117, 2115)])
def test_prices_fall_on_the_exchange_steps(price, expected):
    assert on_step(price) == pytest.approx(expected)
    assert forecast(price, [0.0]) == pytest.approx(expected)


@pytest.mark.parametrize("price, expected", [(27.713, 27.71), (49.996, 50), (89.27, 89.25), (163.48, 163.5)])
def test_funds_have_their_own_steps(price, expected):
    np.testing.assert_allclose(forecast(price, [0.0], fund=True), expected)


def test_funds_have_no_common_price_limit():
    np.testing.assert_allclose(forecast(100.0, [-0.3, 0.3], fund=True), [[74.1, 135.0]] * len(TARGETS))


def test_only_the_next_day_is_kept_within_the_price_limits():
    low, high = limits(21.65, DAY)
    assert (low, high) == pytest.approx((19.5, 23.8))  # 19.485 與 23.815 不足一個升降單位的部分不計
    price = forecast(21.65, [-0.3, 0, 0.3])
    tomorrow = DAYS[:, 0] == 1
    np.testing.assert_allclose(price[tomorrow], [[19.5, 21.65, 23.8]] * tomorrow.sum())
    assert (price[~tomorrow, 0] < 19).all() and (price[~tomorrow, 2] > 24).all()
    assert limits(100.0, np.datetime64("2015-05-28")) == pytest.approx((93, 107))
    assert limits(100.0, np.datetime64("2015-05-29")) == pytest.approx((90, 110))


def test_stocks_without_an_actual_price_are_untouched():
    rng = np.random.default_rng(0)
    quantiles = np.sort(rng.normal(0, 3, (4, len(TARGETS), 9)), axis=-1).astype(np.float32)
    close, vol, day = np.array([50.0, np.nan, 600.0, np.nan]), np.full(4, 0.03), np.full(4, DAY)
    out = tradable(quantiles, close, vol, day)
    np.testing.assert_array_equal(out[[1, 3]], quantiles[[1, 3]])
    assert (np.diff(out, axis=-1) >= -1e-6).all() and not np.allclose(out[0], quantiles[0], atol=1e-4)
    assert out.dtype == np.float32


def test_actual_price_follows_the_next_reference_price():
    """最後三天除息：之前的還原價是實際價格的 0.9 倍，除息前一天要換成隔天的開盤參考價。"""
    index = pd.bdate_range("2026-01-01", periods=6)
    actual = pd.Series([100.0, 101, 102, 92, 93, 94], index)
    close = actual * [0.9, 0.9, 0.9, 1, 1, 1]
    np.testing.assert_allclose(actual_price(close, actual), [100, 101, 91.8, 92, 93, 94])
    np.testing.assert_allclose(actual_price(close, actual.drop(index[[1, 5]])), [100, 101, 91.8, 92, 93, 94])  # 缺的日子用前後的倍數
    np.testing.assert_allclose(actual_price(close, actual.replace(101, 0.0)), [100, 101, 91.8, 92, 93, 94])
    assert actual_price(close, actual[:0]).isna().all()
