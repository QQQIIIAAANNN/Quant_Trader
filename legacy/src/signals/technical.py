"""L3 技術指標、進場條件與出場訊號。"""

import pandas as pd

from quant_trader.signals.prices import above

# 進場條件：設定檔 technical.filters（全部成立）與 technical.setups（任一成立）用名稱引用
CONDITION_COLUMNS = {
    "trend": "trend_ok",
    "macd": "macd_ok",
    "pullback": "pullback",
    "breakout": "breakout",
}
SIGNAL_COLUMNS = list(CONDITION_COLUMNS.values())


def add_indicators(ohlcv: pd.DataFrame, params: dict) -> pd.DataFrame:
    """加上均線、ATR、RSI、量能、MACD 欄位。"""
    close = ohlcv["close"]
    dif, signal = macd(close, **params["macd_periods"])
    return ohlcv.assign(
        ma_short=close.rolling(params["ma_short"]).mean(),
        ma_long=close.rolling(params["ma_long"]).mean(),
        atr=average_true_range(ohlcv, params["atr_window"]),
        rsi=relative_strength_index(close, params["rsi_window"]),
        volume_ma=ohlcv["volume"].rolling(params["breakout"]["volume_window"]).mean(),
        prior_high=close.rolling(params["breakout"]["high_window"]).max().shift(1),
        macd_dif=dif,
        macd_signal=signal,
    )


def add_signals(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """加上 SIGNAL_COLUMNS 布林欄（需先 add_indicators）。"""
    return df.assign(
        trend_ok=trend_ok(df, params),
        macd_ok=macd_momentum(df, params["macd_above_zero"]),
        pullback=pullback_setup(df, params),
        breakout=breakout_setup(df, params),
    )


def average_true_range(ohlcv: pd.DataFrame, window: int) -> pd.Series:
    prev_close = ohlcv["close"].shift(1)
    true_range = pd.concat(
        [
            ohlcv["high"] - ohlcv["low"],
            (ohlcv["high"] - prev_close).abs(),
            (ohlcv["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.rolling(window).mean()


def relative_strength_index(close: pd.Series, window: int) -> pd.Series:
    """Wilder RSI。"""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss
    return (100 - 100 / (1 + rs)).where(loss > 0, 100.0).where(gain.notna())


def macd(close: pd.Series, fast: int, slow: int, signal: int) -> tuple[pd.Series, pd.Series]:
    """回傳 (DIF, 訊號線)。DIF = 快 EMA − 慢 EMA，訊號線 = DIF 的 EMA。"""
    dif = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    return dif, dif.ewm(span=signal, adjust=False).mean()


def macd_momentum(df: pd.DataFrame, above_zero: bool) -> pd.Series:
    """動能：DIF > 訊號線（柱狀體為正）；above_zero 時另需 DIF > 0。"""
    rising = df["macd_dif"] > df["macd_signal"]
    return rising & (df["macd_dif"] > 0) if above_zero else rising


def trend_ok(df: pd.DataFrame, params: dict) -> pd.Series:
    """收盤 > MA60、MA20 > MA60、MA60 斜率 > 0。"""
    slope = df["ma_long"].diff(params["ma_slope_window"])
    return (df["close"] > df["ma_long"]) & (df["ma_short"] > df["ma_long"]) & (slope > 0)


def pullback_setup(df: pd.DataFrame, params: dict) -> pd.Series:
    """RSI 曾跌破門檻、最低價曾觸及 MA20 + ATR 以下，且今日收盤 > 昨日最高。"""
    p = params["pullback"]
    rsi_dipped = _happened_within(df["rsi"] < p["rsi_below"], p["rsi_lookback"])
    near_ma = df["low"] <= df["ma_short"] + p["touch_atr"] * df["atr"]
    touched = _happened_within(near_ma, p["touch_lookback"])
    reversal = above(df["close"], df["high"].shift(1))
    return rsi_dipped & touched & reversal


def breakout_setup(df: pd.DataFrame, params: dict) -> pd.Series:
    """收盤創 N 日新高且量能放大。"""
    p = params["breakout"]
    return above(df["close"], df["prior_high"]) & (df["volume"] > p["volume_ratio"] * df["volume_ma"])


def _happened_within(condition: pd.Series, window: int) -> pd.Series:
    return condition.astype(float).rolling(window, min_periods=1).max() > 0
