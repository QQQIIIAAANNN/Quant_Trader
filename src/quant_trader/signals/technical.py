"""L3 技術指標、進場條件與出場訊號。"""

import pandas as pd

from quant_trader.signals.candles import bearish_candle, bullish_candle
from quant_trader.signals.prices import above

# 進場條件：設定檔 technical.filters（全部成立）與 technical.setups（任一成立）用名稱引用
CONDITION_COLUMNS = {
    "trend": "trend_ok",
    "macd": "macd_ok",
    "pullback": "pullback",
    "breakout": "breakout",
    "bb_breakout": "bb_breakout",
    "bb_pullback": "bb_pullback",
    "kd_cross": "kd_cross",
    "candle": "bullish_candle",
}
# 出場訊號：設定檔 risk.exit_signals 用名稱引用（欄位同名）
EXIT_SIGNALS = ["kd_dead", "macd_dead", "bb_mid_break", "bearish_candle"]
SIGNAL_COLUMNS = list(CONDITION_COLUMNS.values()) + EXIT_SIGNALS


def add_indicators(ohlcv: pd.DataFrame, params: dict) -> pd.DataFrame:
    """加上均線、ATR、RSI、量能、MACD、布林通道、KD 欄位。"""
    close = ohlcv["close"]
    dif, signal = macd(close, **params["macd_periods"])
    bb_mid, bb_upper, bb_lower = bollinger(close, params["bollinger"]["window"], params["bollinger"]["width"])
    k, d = stochastic_kd(ohlcv, params["kd"]["window"], params["kd"]["smooth"])
    return ohlcv.assign(
        ma_short=close.rolling(params["ma_short"]).mean(),
        ma_long=close.rolling(params["ma_long"]).mean(),
        atr=average_true_range(ohlcv, params["atr_window"]),
        rsi=relative_strength_index(close, params["rsi_window"]),
        volume_ma=ohlcv["volume"].rolling(params["breakout"]["volume_window"]).mean(),
        prior_high=close.rolling(params["breakout"]["high_window"]).max().shift(1),
        macd_dif=dif,
        macd_signal=signal,
        bb_mid=bb_mid,
        bb_upper=bb_upper,
        bb_lower=bb_lower,
        k=k,
        d=d,
    )


def add_signals(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """加上 SIGNAL_COLUMNS 布林欄（需先 add_indicators）。"""
    kd = params["kd"]
    return df.assign(
        trend_ok=trend_ok(df, params),
        macd_ok=macd_momentum(df, params["macd_above_zero"]),
        pullback=pullback_setup(df, params),
        breakout=breakout_setup(df, params),
        bb_breakout=crossed_above(df["close"], df["bb_upper"]),
        bb_pullback=bollinger_pullback(df, params["bollinger"]["touch_lookback"]),
        kd_cross=crossed_above(df["k"], df["d"]) & (df["k"].shift(1) < kd["cross_below"]),
        bullish_candle=bullish_candle(df, params["candle"]),
        kd_dead=crossed_above(df["d"], df["k"]) & (df["k"].shift(1) > kd["dead_above"]),
        macd_dead=crossed_above(df["macd_signal"], df["macd_dif"]),
        bb_mid_break=df["close"] < df["bb_mid"],
        bearish_candle=bearish_candle(df, params["candle"]),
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


def bollinger(close: pd.Series, window: int, width: float) -> tuple[pd.Series, pd.Series, pd.Series]:
    """回傳 (中軌, 上軌, 下軌)。中軌 = N 日均線，上下軌 = 中軌 ± width × 標準差。"""
    mid = close.rolling(window).mean()
    band = width * close.rolling(window).std(ddof=0)
    return mid, mid + band, mid - band


def stochastic_kd(ohlcv: pd.DataFrame, window: int, smooth: int) -> tuple[pd.Series, pd.Series]:
    """台股慣用 KD：RSV = (收盤 − N 日最低) / (N 日最高 − N 日最低)；K、D 各以 1/smooth 平滑。"""
    low = ohlcv["low"].rolling(window).min()
    high = ohlcv["high"].rolling(window).max()
    rsv = ((ohlcv["close"] - low) / (high - low) * 100).where(high > low, 50.0).where(low.notna())
    k = rsv.ewm(alpha=1 / smooth, adjust=False).mean()
    return k, k.ewm(alpha=1 / smooth, adjust=False).mean()


def macd_momentum(df: pd.DataFrame, above_zero: bool) -> pd.Series:
    """動能：DIF > 訊號線（柱狀體為正）；above_zero 時另需 DIF > 0。"""
    rising = df["macd_dif"] > df["macd_signal"]
    return rising & (df["macd_dif"] > 0) if above_zero else rising


def bollinger_pullback(df: pd.DataFrame, lookback: int) -> pd.Series:
    """近 N 日最低價曾觸及中軌，今日收盤站回中軌之上且高於昨日最高。"""
    touched = _happened_within(df["low"] <= df["bb_mid"], lookback)
    return touched & (df["close"] > df["bb_mid"]) & above(df["close"], df["high"].shift(1))


def crossed_above(fast: pd.Series, slow: pd.Series) -> pd.Series:
    """今日 fast > slow，昨日 fast ≤ slow。"""
    return (fast > slow) & (fast.shift(1) <= slow.shift(1))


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
