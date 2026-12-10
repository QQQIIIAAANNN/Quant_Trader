"""L1 總經環境。"""

import numpy as np
import pandas as pd

from quant_trader.models import Market, Regime
from quant_trader.signals.timing import align_next_day, align_same_day

US_SOURCED = ("us_trend", "vix", "rates", "fx")


def component_scores(
    us_index: pd.Series, tw_index: pd.Series, macro: dict[str, pd.Series], params: dict
) -> dict[str, pd.Series]:
    """五個條件各 -1/0/+1，保留各自原始日曆。資料不足時為 0。"""
    rate_change = macro["us2y"].diff(params["us2y_window"])
    fx_change_pct = macro["usdtwd"].pct_change(params["usdtwd_window"]) * 100
    return {
        "us_trend": _trend(us_index, params["ma_long"]),
        "tw_trend": _trend(tw_index, params["ma_long"]),
        "vix": _vote(macro["vix"] < params["vix_low"], macro["vix"] > params["vix_high"]),
        "rates": _vote(rate_change < params["us2y_down"], rate_change > params["us2y_up"]),
        "fx": _vote(fx_change_pct < params["usdtwd_down_pct"], fx_change_pct > params["usdtwd_up_pct"]),
    }


def regime_score(components: dict[str, pd.Series], calendar: pd.DatetimeIndex, market: Market) -> pd.Series:
    """對齊到指定市場日曆後加總。台股決策時，美股來源的條件只能用前一個美股交易日。"""
    lagged = US_SOURCED if market is Market.TW else ()
    aligned = [
        (align_next_day if name in lagged else align_same_day)(series, calendar)
        for name, series in components.items()
    ]
    return pd.concat(aligned, axis=1).fillna(0).sum(axis=1).astype(int)


def classify(score: pd.Series, params: dict) -> pd.Series:
    """分數 → Regime（object 型別，避免 pandas 轉成純字串）。"""
    return pd.Series([_regime_of(value, params) for value in score], index=score.index, dtype=object)


def exposure_cap(regime: Regime, params: dict) -> float:
    return params["exposure_cap"][regime.value]


def _regime_of(score: int, params: dict) -> Regime:
    if score >= params["risk_on_min"]:
        return Regime.RISK_ON
    if score <= params["risk_off_max"]:
        return Regime.RISK_OFF
    return Regime.NEUTRAL


def _trend(close: pd.Series, window: int) -> pd.Series:
    return pd.Series(np.sign(close - close.rolling(window).mean()), index=close.index).fillna(0)


def _vote(positive: pd.Series, negative: pd.Series) -> pd.Series:
    return positive.astype(int) - negative.astype(int)
