"""台股價格的交易所規則：一定落在升降單位上，隔日不會超過漲跌停。把預測調整到真的能成交的價位。

這是規定，不是從資料學來的，所以不會過擬合。
"""

import re

import numpy as np

from quant_trader.forecast.panel import TARGETS

STOCK = re.compile(r"[1-9]\d{3}\.TWO?")  # ETF 的升降單位與漲跌幅另有規定，不套用
LEVELS = [10, 50, 100, 500, 1000]  # 股價到這些價位（元），升降單位換下一級
STEPS = np.array([0.01, 0.05, 0.1, 0.5, 1, 5])
WIDER = np.datetime64("2015-05-29")  # 這天收盤後的預測起，漲跌幅上限由 7% 放寬為 10%
DAYS = np.array([d for d, _ in TARGETS])[:, None]
EXACT = 1e-6  # 已經剛好落在升降單位上時，避免浮點誤差多退一格


def on_step(price, whole=np.round):
    """whole：不足一個升降單位的部分怎麼取整。"""
    step = STEPS[np.searchsorted(LEVELS, price, side="right")]
    return whole(price / step) * step


def limits(close, day):
    """隔日的跌停與漲停價。"""
    cap = np.where(day >= WIDER, 0.10, 0.07)
    lowest = on_step(close * (1 - cap), lambda steps: np.ceil(steps - EXACT))
    return lowest, on_step(close * (1 + cap), lambda steps: np.floor(steps + EXACT))


def tradable(quantiles, close, vol, day):
    """調整 [樣本, 目標, 分位數] 的標準化漲跌；close 是昨收的實際價格，NaN 的樣本（美股與 ETF）維持原樣。"""
    known, out = np.isfinite(close), np.array(quantiles)
    close, vol, day = (np.asarray(part)[known, None, None] for part in (close, vol, day))
    unit = vol * np.sqrt(DAYS)
    price = on_step(close * np.exp(out[known] * unit))
    price = np.where(DAYS == 1, np.clip(price, *limits(close, day)), price)
    out[known] = np.log(price / close) / unit
    return out
