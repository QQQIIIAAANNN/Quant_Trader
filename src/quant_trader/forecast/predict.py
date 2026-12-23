"""預測指定股票接下來的 K 線與趨勢。

    python -m quant_trader.forecast.predict 2330.TW AAPL

起點是最近一個已收盤的交易日。另一市場的隔夜走勢對下一根最有幫助：
台股在美股收盤後、美股在台股收盤後執行，且都要在該市場開盤前。
"""

import argparse
import functools
import logging

import numpy as np
import pandas as pd
import torch
import yfinance as yf

from quant_trader.config import FORECAST as CFG
from quant_trader.data.market import clean_ohlcv, normalize_ohlcv
from quant_trader.forecast.network import TAUS
from quant_trader.forecast.panel import CONTEXT, FIELDS, HORIZONS, TARGETS, clean, features, market_state, stamps
from quant_trader.forecast.train import restore

HISTORY = "2y"
MARKETS = list(CFG["markets"])
FIELD_NAMES = dict(open="開盤", high="最高", low="最低", close="收盤")
PRICES = ["Open", "High", "Low", "Close"]
DAILY = dict(Open="first", High="max", Low="min", Close="last", Volume="sum")
QUOTE = dict(High="regularMarketDayHigh", Low="regularMarketDayLow", Close="regularMarketPrice", Volume="regularMarketVolume")


def recent(symbol):
    """最近兩年的還原日 K，最後一列是最近一個已收盤的交易日。

    Yahoo 的日 K 會缺幾天，以小時線補上；最後一天若缺，高低收量改用收盤後的報價。
    """
    ticker = yf.Ticker(symbol)
    daily = ticker.history(period=HISTORY, auto_adjust=False).dropna()
    if daily.empty:
        raise ValueError(f"查無行情：{symbol}")
    hours = ticker.history(period=HISTORY, interval="1h", auto_adjust=False)
    frame = daily.combine_first(hours.groupby(hours.index.normalize()).agg(DAILY))
    quote = ticker.history_metadata
    last, session = quote["regularMarketTime"].normalize(), quote["currentTradingPeriod"]["regular"]
    if last not in daily.index:
        frame.loc[last, list(QUOTE)] = [quote[key] for key in QUOTE.values()]
    if session["start"] <= pd.Timestamp.now(tz="UTC") < session["end"]:
        frame = frame[frame.index < session["start"].normalize()]  # 當日 K 線還沒收完
    adjust = (frame["Adj Close"] / frame.Close).ffill()
    frame[PRICES] = frame[PRICES].mul(adjust, axis=0)
    return clean_ohlcv(normalize_ohlcv(frame))


def inputs(symbol, load):
    """最近一個收盤日的模型輸入、收盤價與日波動；計算方式和訓練樣本相同。"""
    market = "TW" if symbol.endswith((".TW", ".TWO")) else "US"
    state = market_state(market, load)
    frame = clean(load(symbol))
    frame = frame[frame.index <= state.index[-1]]
    x, window = features(frame, state).iloc[-1], frame.iloc[-CONTEXT:]
    if len(window) < CONTEXT or window.segment.nunique() > 1 or x.isna().any():
        raise ValueError(f"{symbol} 近期連續行情不足 {CONTEXT} 日，無法預測")
    arrays = (window[FIELDS].to_numpy(np.float32), stamps(window.index), x.to_numpy(np.float32)[None], MARKETS.index(market))
    return arrays, dict(symbol=symbol, market=market, day=window.index[-1], close=window.close.iloc[-1], vol=np.exp(x.vol20))


def overnight(info, load):
    """起點之後，另一市場最近一次收盤的日期；還沒有新的收盤時為 None。"""
    settings = CFG["markets"][info["market"]]
    last = load(settings["leads"][0]).index[-1]
    return last if last > info["day"] - pd.Timedelta(days=settings["lead_lag"]) else None


def bars_table(info, quantiles):
    """各預測日的中位數 K 線與收盤的 80% 區間。"""
    rows = {}
    for (days, field), q in zip(TARGETS, quantiles):
        price = info["close"] * np.exp(q * info["vol"] * days**0.5)
        row = rows.setdefault(f"+{days}日", {})
        row[FIELD_NAMES[field]] = f"{price[TAUS.index(0.5)]:,.2f}"
        if field == "close":
            row["收盤80%區間"] = f"{price[TAUS.index(0.1)]:,.2f}～{price[TAUS.index(0.9)]:,.2f}"
    return pd.DataFrame(rows).T.fillna("")


def trend_table(chance):
    columns = [f"{h}日" for h in HORIZONS]
    index = ["上漲機率", "贏過同市場主要股票的機率"]
    return pd.DataFrame(chance.reshape(2, -1), index, columns).map("{:.0%}".format)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("symbols", nargs="+", help="Yahoo 代號，例如 2330.TW、6488.TWO、AAPL")
    parser.add_argument("--run", default=CFG["live"], help="使用的模型版本")
    args = parser.parse_args()
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    load, device = functools.cache(recent), "cuda" if torch.cuda.is_available() else "cpu"
    arrays, infos = zip(*(inputs(symbol, load) for symbol in args.symbols))
    window, stamp, x, market = (torch.as_tensor(np.stack(part), device=device) for part in zip(*arrays))
    quantiles, chance = restore(args.run).to(device).infer(window, stamp.long(), x, market)
    for info, q, up in zip(infos, quantiles, chance):
        lead = overnight(info, load)
        print(f"\n{info['symbol']}　{info['day']:%Y-%m-%d} 收盤 {info['close']:,.2f}")
        print(f"已納入另一市場 {lead:%m-%d} 收盤" if lead else "另一市場還沒有新的收盤，等它收盤後再預測較準")
        print(bars_table(info, q).to_string())
        print(trend_table(up).to_string())


if __name__ == "__main__":
    main()
