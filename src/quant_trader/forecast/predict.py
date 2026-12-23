"""預測指定股票接下來的 K 線與趨勢。

    python -m quant_trader.forecast.predict 2330.TW AAPL

起點是最近一個已收盤的交易日，並納入其他市場到執行當下的隔夜走勢，因此越接近開盤越準。台北時間：
台股在 08:20～09:00（美股已收盤、日韓已開盤），美股在 18:15 到開盤前（亞股已收盤、歐股已開盤）。
"""

import argparse
import functools
import logging

import numpy as np
import pandas as pd
import requests
import torch
import yfinance as yf

from quant_trader.config import FORECAST as CFG
from quant_trader.data.market import clean_ohlcv, normalize_ohlcv
from quant_trader.data.reports import fetch_reports, next_report
from quant_trader.forecast.features import clean, features, market_state
from quant_trader.forecast.network import TAUS
from quant_trader.forecast.panel import CONTEXT, FIELDS, HORIZONS, TARGETS, stamps
from quant_trader.forecast.train import LIVE, restore

MARKETS = list(CFG["markets"])
FIELD_NAMES = dict(open="開盤", high="最高", low="最低", close="收盤")
PRICES = ["Open", "High", "Low", "Close"]
DAILY = dict(Open="first", High="max", Low="min", Close="last", Volume="sum")
QUOTE = dict(High="regularMarketDayHigh", Low="regularMarketDayLow", Close="regularMarketPrice", Volume="regularMarketVolume")
REPORT_DAYS = 1100  # 特徵需要的財報紀錄長度（日曆天）


def recent(symbol):
    """最近五年的還原日 K，最後一列是最近一個已收盤的交易日；盤中時另有只含開盤價的當日。

    Yahoo 的日 K 會缺幾天，以小時線補上；最後一天若缺，高低收量改用收盤後的報價。
    """
    ticker = yf.Ticker(symbol)
    daily = ticker.history(period="5y", auto_adjust=False).dropna()
    if daily.empty:
        raise ValueError(f"查無行情：{symbol}")
    hours = ticker.history(period="2y", interval="1h", auto_adjust=False)
    frame = daily.combine_first(hours.groupby(hours.index.normalize()).agg(DAILY))
    quote = ticker.history_metadata
    last, session = quote["regularMarketTime"].normalize(), quote["currentTradingPeriod"]["regular"]
    if last not in daily.index:
        frame.loc[last, list(QUOTE)] = [quote.get(key, np.nan) for key in QUOTE.values()]  # 部分指數沒有成交量
    adjust = (frame["Adj Close"] / frame.Close).ffill()
    frame[PRICES] = frame[PRICES].mul(adjust, axis=0)
    bars = clean_ohlcv(normalize_ohlcv(frame))
    if session["start"] <= pd.Timestamp.now(tz="UTC") < session["end"]:
        bars.loc[session["start"].tz_localize(None).normalize() :, ["high", "low", "close", "volume"]] = np.nan
    return bars


def next_session(market, last):
    """要預測的下一個交易日：最後收盤日之後的平日；長假後以今天為準。"""
    today = pd.Timestamp.now(tz=CFG["markets"][market]["zone"]).tz_localize(None).normalize()
    return max(last + pd.offsets.BDay(), today)


def waiting(market, day, following, load):
    """還沒收盤或開盤、這次沒有納入的來源。"""
    settings = CFG["markets"][market]
    before = day - pd.Timedelta(days=settings["close_lag"])
    late = [name for name in settings["closes"] if load(name).close.dropna().index[-1] <= before]
    return late + [name for name in settings["opens"] if following not in load(name).open.dropna().index]


def report_times(symbol, day):
    """美股近三年與下一次的財報時間；來源暫時連不上時當作沒有紀錄，照樣可以預測。"""
    try:
        return fetch_reports(symbol, day - pd.Timedelta(days=REPORT_DAYS)) + next_report(symbol)
    except requests.RequestException as error:
        print(f"{symbol} 的財報時間暫時抓不到：{error}")
        return []


def inputs(symbol, load):
    """最近一個收盤日的模型輸入，與換算價格需要的資訊；計算方式和訓練樣本相同。"""
    market = "TW" if symbol.endswith((".TW", ".TWO")) else "US"
    following = next_session(market, load(CFG["markets"][market]["calendar"]).close.dropna().index[-1])
    state = market_state(market, load, following)
    frame = clean(load(symbol))
    frame = frame[frame.index <= state.index[-1]]
    day = frame.index[-1]
    reports = report_times(symbol, day) if market == "US" else []
    x, window = features(frame, state, market, reports).iloc[-1], frame.iloc[-CONTEXT:]
    if len(window) < CONTEXT or window.segment.nunique() > 1 or x.isna().any():
        raise ValueError(f"{symbol} 近期連續行情不足 {CONTEXT} 日，無法預測")
    arrays = (window[FIELDS].to_numpy(np.float32), stamps(window.index), x.to_numpy(np.float32)[None], MARKETS.index(market))
    late = waiting(market, day, following, load)
    return arrays, dict(symbol=symbol, day=day, close=window.close.iloc[-1], vol=np.exp(x.vol20), waiting=late)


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
    quantiles, chance = restore(args.run, LIVE).to(device).infer(window, stamp.long(), x, market)
    for info, q, up in zip(infos, quantiles, chance):
        print(f"\n{info['symbol']}　{info['day']:%Y-%m-%d} 收盤 {info['close']:,.2f}")
        if info["waiting"]:
            print(f"這次沒有納入：{'、'.join(info['waiting'])}；除非休市，等它們更新後再預測較準")
        print(bars_table(info, q).to_string())
        print(trend_table(up).to_string())


if __name__ == "__main__":
    main()
