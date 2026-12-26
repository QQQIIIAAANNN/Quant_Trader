"""只讀取完整日線。歷史分布是獨立的圖表參考，不存為模型預測。"""

from functools import cache

import numpy as np
import pandas as pd
import requests

from quant_trader.config import CONFIG_DIR, FORECAST, load_yaml
from quant_trader.data.market import PRICE_COLUMNS, clean_ohlcv
from quant_trader.data.sessions import following_days, schedule
from quant_trader.forecast.snapshot import DAYS, TRENDS

BENCHMARKS = {"0050.TW": "TW", "006208.TW": "TW", "SPY": "US", "QQQ": "US", "VOO": "US"}


@cache
def symbols():
    stocks = load_yaml(CONFIG_DIR / "universe_wide.yaml")
    return {s: m for m in ("TW", "US") for s in stocks[m]["listed"]} | BENCHMARKS


def market_of(symbol):
    if not isinstance(symbol, str) or symbol not in symbols():
        raise ValueError("請選擇股票池中的代號")
    return symbols()[symbol]


def last_close(market, now):
    days = schedule(market)
    return days.index[days.close <= now][-1].date().isoformat()


def history(symbol, now):
    market = market_of(symbol)
    response = requests.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
        params={"interval": "1d", "range": "5y"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=12,
    )
    response.raise_for_status()
    data = response.json()["chart"]["result"][0]
    if data["meta"]["symbol"].upper() != symbol:
        raise ValueError("行情代號不符")
    timestamps = pd.to_datetime(data["timestamp"], unit="s", utc=True)
    zone = FORECAST["markets"][market]["zone"]
    dates = timestamps.tz_convert(zone).tz_localize(None).normalize()
    indicators = data["indicators"]
    bars = pd.DataFrame(indicators["quote"][0], index=dates)
    bars["adjusted"] = indicators["adjclose"][0]["adjclose"]
    bars = bars[~bars.index.duplicated(keep="last")].sort_index()
    trading = schedule(market)
    completed = trading.index[trading.close <= now]
    bars = bars.loc[bars.index.isin(completed)].dropna()
    bars = bars[(bars.adjusted > 0) & (bars.close > 0) & (bars.open > 0) & (bars.volume > 0)]
    bars[PRICE_COLUMNS] = bars[PRICE_COLUMNS].mul(bars.adjusted / bars.close, axis=0)
    bars = clean_ohlcv(bars.drop(columns="adjusted"))
    if bars.empty or not np.isfinite(bars.to_numpy()).all():
        raise ValueError("尚無可用的已收盤日 K")
    bars["day"] = bars.index.strftime("%Y-%m-%d")
    return bars.to_dict("records")


def reference(bars, market):
    """近 252 組完整交易日報酬的經驗分布，依各期獨立取樣。"""
    if len(bars) < 80:
        return []
    frame = pd.DataFrame(bars[-400:]).set_index("day")
    frame.index = pd.to_datetime(frame.index)
    frame = frame.reindex(schedule(market).loc[frame.index[0] : frame.index[-1]].index)
    future = following_days(market, frame.index[-1])
    targets = []
    for days in DAYS:
        valid = frame.close.rolling(days + 1).count() == days + 1
        ratios = frame[PRICE_COLUMNS].div(frame.close.shift(days), axis=0)[valid].tail(252)
        if len(ratios) < 60:
            return []
        prices = ratios * frame.close.iloc[-1]
        row = prices.median().to_dict() if days <= 5 else {"close": prices.close.median()}
        row.update(
            days=days,
            day=future.index[days - 1].date().isoformat(),
            n=len(prices),
            p10=prices.close.quantile(0.1),
            p90=prices.close.quantile(0.9),
        )
        if days in TRENDS:
            row.update(up=(ratios.close > 1).mean(), beat=None)
        targets.append(row)
    return targets
