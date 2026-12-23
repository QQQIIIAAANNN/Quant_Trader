"""依市場交易日分割不重疊持有期，訊號只讀取收盤前可用的行情。"""
import math
from functools import lru_cache

import numpy as np
import pandas as pd

from quant_trader.backtest.costs import trade_cost
from quant_trader.config import market_of, resolve_path, tradable_tickers
from quant_trader.data.market import clean_ohlcv
from quant_trader.models import Market, Side
from quant_trader.signals.prices import above
from research.trend.fundamentals import END, PARAMS, SETTINGS, UNIVERSE


class MissingQuote(ValueError):
    """換倉日報價不全，無法可靠估算該組合。"""


@lru_cache(maxsize=32)
def prices(symbol):
    cfg = SETTINGS["data"]
    name = f"ohlcv_{symbol}_{cfg['history_start']}_{END}.parquet"
    return clean_ohlcv(pd.read_parquet(resolve_path(cfg["cache_dir"]) / name))


def technical(bars, market, params=PARAMS):
    close, volume = bars.close, bars.volume
    fast = close.rolling(params["fast"]).mean()
    slow = close.rolling(params["slow"]).mean()
    ret = close.pct_change(fill_method=None)
    vol = ret.rolling(params["volatility"]).std()
    median_vol = volume.shift().rolling(20).median()
    turnover = (volume * close).rolling(20).median()
    momentum = close.pct_change(params["momentum"], fill_method=None)
    liquid = ((turnover >= params["min_turnover"][market.value])
              & (volume >= median_vol * params["min_volume_ratio"]) & (volume > 0)
              & (ret.abs() < params["max_jump"])
              & above(bars.high, bars.low))
    trend = liquid & above(close, fast) & above(fast, slow) & (momentum > 0)
    return pd.DataFrame(dict(liquid=liquid, trend=trend, score=momentum/vol.where(vol > 0)))


def trade(market, budget, entry, exit_price):
    """整股交易、雙邊計費，現金不足時縮小買入股數。"""
    costs = SETTINGS["costs"][market.value.lower()]
    if not 0 < entry < math.inf or not 0 < exit_price < math.inf:
        raise ValueError("進出場價格無效")
    qty = math.floor(budget / entry)
    while qty > 0:
        paid = entry * qty + trade_cost(market, Side.BUY, entry, qty, costs)
        if paid <= budget:
            proceeds = exit_price * qty - trade_cost(market, Side.SELL, exit_price, qty, costs)
            return qty, paid, proceeds
        qty -= max(1, math.ceil((paid - budget) / entry))
    return 0, 0., 0.


def periods(calendar, start, end, horizon):
    days = calendar[(calendar >= pd.Timestamp(start)) & (calendar <= pd.Timestamp(end))]
    return [days[i:i+horizon+1] for i in range(0, len(days)-horizon, horizon)]


def observations(market, start, end, horizon=None):
    symbol = SETTINGS["backtest"]["benchmarks"][market.value]
    ref = prices(symbol)
    calendar = prices("SPY" if market == Market.US else "_TWII").index
    calendar = calendar[calendar >= ref.index[0]]
    ref = ref.reindex(calendar)
    rounds = periods(calendar, start, end, horizon or PARAMS["horizon"])
    budget = SETTINGS["capital"][market.value.lower()]["initial"] / PARAMS["slots"]
    rows = []
    for ticker in tradable_tickers(UNIVERSE):
        if market_of(ticker) != market:
            continue
        bars = prices(ticker)
        signals = technical(bars, market).reindex(calendar)
        bars = bars.reindex(calendar)
        for dates in rounds:
            t, entry, end_day = dates[0], dates[1], dates[-1]
            signal = signals.loc[t]
            if not np.isfinite(signal.score) or not signal.liquid:
                continue
            first, last = bars.at[entry, "open"], bars.at[end_day, "close"]
            if not np.isfinite([first, last, ref.at[entry, "open"], ref.at[end_day, "close"]]).all():
                raise MissingQuote(f"{ticker} {entry}～{end_day} 缺少成交價")
            qty, paid, proceeds = trade(market, budget, first, last)
            if not qty:
                raise ValueError(f"{ticker} 單筆本金不足，無法建立標籤")
            rows.append(dict(symbol=ticker, market=market.value, date=t, entry=entry, end=end_day,
                             trend=signal.trend, score=signal.score, net=proceeds/paid - 1,
                             benchmark=ref.at[end_day, "close"]/ref.at[entry, "open"] - 1))
    return pd.DataFrame(rows), rounds
