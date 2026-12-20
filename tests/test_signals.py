import numpy as np
import pandas as pd
import pytest

from conftest import make_ohlcv
from quant_trader.models import Market, Regime
from quant_trader.signals import candles, regime, technical
from quant_trader.signals.supply_chain import chain_strength
from quant_trader.signals.timing import align_next_day, align_same_day


def test_align_next_day_uses_only_prior_dates():
    us = pd.Series([1.0, 2.0], index=pd.to_datetime(["2024-01-02", "2024-01-03"]))
    tw = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    assert align_next_day(us, tw).tolist()[1:] == [1.0, 2.0]
    assert np.isnan(align_next_day(us, tw).iloc[0])
    assert align_same_day(us, tw).tolist() == [1.0, 2.0, 2.0]


@pytest.fixture
def technical_params(base_settings):
    """預設參數（MA20／MA60），合成序列長度依此設計。"""
    return base_settings["technical"]


def _signals(closes, params, volume=None):
    bars = make_ohlcv(closes)
    if volume is not None:
        bars["volume"] = volume
    return technical.add_signals(technical.add_indicators(bars, params), params)


def test_uptrend_sets_trend_ok(technical_params):
    df = _signals(np.linspace(100, 160, 120), technical_params)
    assert df["trend_ok"].iloc[-1]
    assert not _signals(np.linspace(160, 100, 120), technical_params)["trend_ok"].iloc[-1]


def test_breakout_requires_volume(technical_params):
    closes = list(np.linspace(100, 130, 100)) + [129.0] * 20 + [135.0]
    quiet = _signals(closes, technical_params)
    volume = pd.Series(1_000_000.0, index=quiet.index)
    volume.iloc[-1] = 3_000_000.0
    loud = _signals(closes, technical_params, volume)
    assert not quiet["breakout"].iloc[-1]
    assert loud["breakout"].iloc[-1]


def test_pullback_then_reversal(technical_params):
    rise = list(np.linspace(100, 150, 100))
    dip = [150 - 2 * i for i in range(1, 7)]  # 跌回 MA20 附近、RSI 走弱
    closes = rise + dip + [dip[-1] * 1.03]
    df = _signals(closes, technical_params)
    assert df["rsi"].iloc[-3] < technical_params["pullback"]["rsi_below"]
    assert df["pullback"].iloc[-1]


def test_macd_momentum_follows_trend(technical_params):
    up = _signals(np.linspace(100, 160, 120), technical_params)
    down = _signals(np.linspace(160, 100, 120), technical_params)
    assert up["macd_dif"].iloc[-1] > 0 and up["macd_ok"].iloc[-1]
    assert not down["macd_ok"].iloc[-1]


def test_kd_bounds_and_golden_cross(technical_params):
    closes = list(np.linspace(100, 80, 30)) + list(np.linspace(80, 90, 10))
    df = _signals(closes, technical_params)
    assert df[["k", "d"]].dropna().stack().between(0, 100).all()
    crosses = df.index[df["kd_cross"]]
    assert len(crosses) == 1 and df.at[crosses[0], "k"] > df.at[crosses[0], "d"]


def test_bollinger_bands_and_breakout(technical_params):
    closes = [100.0, 101.0] * 15 + [110.0]
    df = _signals(closes, technical_params)
    last = df.iloc[-1]
    assert last["bb_upper"] - last["bb_mid"] == pytest.approx(last["bb_mid"] - last["bb_lower"])
    assert last["bb_breakout"] and not df["bb_breakout"].iloc[:-1].any()


def test_candle_patterns():
    bars = pd.DataFrame(
        {
            "open": [10.0, 9.0, 10.0, 10.0, 10.0],
            "high": [10.2, 10.6, 10.1, 11.5, 10.3],
            "low": [9.4, 8.9, 8.8, 9.9, 9.9],
            "close": [9.5, 10.5, 10.05, 10.1, 10.05],
            "atr": [1.0] * 5,
        }
    )
    assert candles.bullish_engulfing(bars).tolist() == [False, True, False, False, False]
    assert candles.hammer(bars, 2.0).tolist() == [False, False, True, False, False]
    assert candles.shooting_star(bars, 2.0).tolist() == [False, False, False, True, False]
    assert candles.long_body(bars, 1.0, up=True).tolist() == [False, True, False, False, False]


def test_rsi_bounds(technical_params):
    df = _signals(100 + 5 * np.sin(np.arange(80) / 3), technical_params)
    assert df["rsi"].dropna().between(0, 100).all()


@pytest.fixture
def regime_params(etf_profile):
    return etf_profile[0]["regime"]


def _components(regime_params, vix, us2y_change, fx_change_pct, trend_up=True):
    days = pd.bdate_range("2020-01-01", periods=260)
    index_close = pd.Series(np.linspace(100, 200, 260) if trend_up else np.linspace(200, 100, 260), index=days)
    us2y = pd.Series(np.r_[np.full(240, 2.0), np.full(20, 2.0 + us2y_change)], index=days)
    usdtwd = pd.Series(np.r_[np.full(240, 30.0), np.full(20, 30.0 * (1 + fx_change_pct / 100))], index=days)
    macro = {"vix": pd.Series(vix, index=days), "us2y": us2y, "usdtwd": usdtwd}
    return regime.component_scores(index_close, index_close, macro, regime_params), days


@pytest.mark.parametrize(
    ("vix", "rate", "fx", "trend_up", "expected"),
    [
        (15.0, -0.2, -2.0, True, 5),
        (35.0, 0.3, 2.0, False, -5),
        (25.0, 0.0, 0.0, True, 2),
        (25.0, -0.1, -0.5, False, -2),  # 中性區間不計分
    ],
)
def test_regime_score(regime_params, vix, rate, fx, trend_up, expected):
    components, days = _components(regime_params, vix, rate, fx, trend_up)
    score = regime.regime_score(components, days, Market.US)
    assert score.iloc[-1] == expected


def test_classify_thresholds(regime_params):
    labels = regime.classify(pd.Series([2, 1, -1, -2]), regime_params).tolist()
    assert labels == [Regime.RISK_ON, Regime.NEUTRAL, Regime.NEUTRAL, Regime.RISK_OFF]
    assert regime.exposure_cap(Regime.RISK_OFF, regime_params) == 0.2


def test_chain_strength_range(etf_profile):
    params = dict(leader_ma=50, leader_return_window=20)
    days = pd.bdate_range("2020-01-01", periods=80)
    up = pd.Series(np.linspace(100, 150, 80), index=days)
    down = pd.Series(np.linspace(150, 100, 80), index=days)
    assert chain_strength({"A": up}, params).iloc[-1] == 1.0
    assert chain_strength({"A": down}, params).iloc[-1] == -1.0
    assert chain_strength({"A": up, "B": down}, params).iloc[-1] == 0.0


def _flows(foreign, trust):
    days = pd.bdate_range("2024-01-01", periods=len(foreign))
    return pd.DataFrame({"foreign_net": foreign, "trust_net": trust, "dealer_net": 0.0}, index=days)


def test_chip_score_rules_and_one_day_delay(etf_profile):
    from quant_trader.signals.chips import chip_score

    params = etf_profile[0]["chips"]
    buying = chip_score(_flows([10.0] * 6, [5.0] * 6), params)
    assert buying.iloc[-1] == 1.0  # 法人合計買超 + 投信連買
    assert np.isnan(buying.iloc[0])  # 延後一日
    selling = chip_score(_flows([-10.0] * 6, [0.0] * 6), params)
    assert selling.iloc[-1] == -0.5
    mixed = chip_score(_flows([-10.0] * 6, [20.0, 20.0, -1.0, 20.0, 20.0, 0.0]), params)
    assert mixed.iloc[-1] == 0.5  # 合計買超但投信未連買
