"""預測指定股票接下來的 K 線與趨勢。

    python -m quant_trader.forecast.predict 2330.TW AAPL
    python -m quant_trader.forecast.predict 2330.TW 8299.TWO --quotes 8299.TWO=1.2

起點是最近一個已收盤的交易日，並納入其他市場到執行當下的隔夜走勢，因此越接近開盤越準。
開盤前的報價會自動抓取：美股是盤前價，台股是台指期與個股期貨。同類股一起跳空時，沒有報價的股票也會跟著修正。
沒有期貨的台股可以自己填試撮價相對前一日收盤的漲跌幅（%），填的優先；台指期的代號是 TX。
開盤後加上 --run opened，改從實際開盤價預測；Yahoo 的台股行情約晚 20 分鐘。
"""

import argparse
import functools
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
import yfinance as yf

from quant_trader.config import FORECAST as CFG
from quant_trader.data import disposition
from quant_trader.data.chips import chips_for, fetch_chips
from quant_trader.data.dividends import reference_ratio
from quant_trader.data.market import PRICE_COLUMNS, clean_ohlcv, normalize_ohlcv
from quant_trader.data.quotes import INDEX, fetch_quotes, futures_now, is_taiwan, premarket_move, quotes_for
from quant_trader.data.reports import fetch_reports, reports_for
from quant_trader.data.sessions import following_days, last_session
from quant_trader.forecast import snapshot
from quant_trader.forecast.features import clean, features, market_state
from quant_trader.forecast.impact import IMPACTS, effect, signals
from quant_trader.forecast.network import TAUS
from quant_trader.forecast.panel import CONTEXT, FIELDS, HORIZONS, TARGETS, gaps_path, live_path, stamps
from quant_trader.forecast.peers import peer_moves
from quant_trader.forecast.prices import STOCK, tradable
from quant_trader.forecast.train import LIVE, restore, settings

MARKETS = list(CFG["markets"])
FIELD_NAMES = dict(open="開盤", high="最高", low="最低", close="收盤")
PRICES = ["Open", "High", "Low", "Close"]
DAILY = dict(Open="first", High="max", Low="min", Close="last", Volume="sum")
QUOTE = dict(High="regularMarketDayHigh", Low="regularMarketDayLow", Close="regularMarketPrice", Volume="regularMarketVolume")
CHIP_DAYS = pd.Timedelta(days=300)  # 籌碼的紀錄長度（日曆天），足以算出平常的大小
HELD_DAYS = pd.Timedelta(days=60)  # 重抓最近幾天的處置公告（日曆天）
WORKERS = 6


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
    if is_taiwan(symbol) and symbol != INDEX:
        return from_reference(symbol, bars, adjusted=(daily.Dividends > 0) | (daily["Stock Splits"] > 0))
    return bars


def from_reference(symbol, bars, adjusted):
    """下一個交易日除權息時，過去的價格先換成從開盤參考價起算；Yahoo 最快要到當天才調整，adjusted 是已經調整的日子。"""
    closed = bars.close.dropna().index[-1]
    following = next_session("TW", closed)
    if following in adjusted.index[adjusted].tz_localize(None).normalize():
        return bars
    try:
        ratio = reference_ratio(symbol, bars.close[closed], following)
    except requests.RequestException as error:
        print(f"{symbol} 的除權息公告暫時抓不到，沒有確認下一個交易日是否除權息：{error}")
        return bars
    if ratio != 1:
        print(f"{symbol} {following:%m-%d} 除權息，從開盤參考價 {bars.close[closed] * ratio:,.2f} 開始預測")
        bars.loc[:closed, PRICE_COLUMNS] *= ratio
    return bars


def next_session(market, last):
    """最後收盤後的第一個交易日，避開週末與休市日。"""
    return following_days(market, last, 1).index[0]


def waiting(market, day, following, load):
    """day 收盤後、following 開盤前會走完，但還沒收盤或開盤的其他市場；休市的不算。"""
    settings, tomorrow = CFG["markets"][market], pd.Timedelta(days=1)
    lag = pd.Timedelta(days=settings["close_lag"])

    def unfinished(name, field, first, last):
        seen = load(name)[field].dropna().index
        due = None if last in seen else last_session(name, first, last)
        return due is not None and due not in seen

    late = [name for name in settings["closes"] if unfinished(name, "close", day - lag + tomorrow, following - lag)]
    return late + [name for name in settings["opens"] if unfinished(name, "open", following, following)]


def moves_so_far(market, day, late, load):
    """還沒收盤的其他市場，從 day 收盤到現在的漲跌，包含美股盤前；上次收盤後還沒有成交或抓不到的不列入。"""
    settings, moves = CFG["markets"][market], {}
    for name in set(late) & set(settings["closes"]):
        close = load(name).close.dropna()
        try:
            now = yf.Ticker(name).history(start=close.index[-1] + pd.Timedelta(days=1), interval="5m", prepost=True, auto_adjust=False)
            moves[name] = np.log(now.Close.dropna().iloc[-1] / close.asof(day - pd.Timedelta(days=settings["close_lag"])))
        except Exception:  # 還沒有成交時 Yahoo 回傳空表或錯誤，種類不一
            continue
    return moves


def overnight(market, load, quotes):
    """下一個交易日、到執行當下的隔夜走勢（最後一列是最近一個收盤日之後），和還沒走完的其他市場。"""
    last = load(CFG["markets"][market]["calendar"]).close.dropna().index[-1]
    following = next_session(market, last)
    late = waiting(market, last, following, load)
    state = market_state(market, load, following, functools.partial(quotes, following), moves_so_far(market, last, late, load))
    return following, state, late


def latest_reports(symbol):
    """歷來與下一次的財報；來源暫時連不上時沿用已存的紀錄，照樣可以預測。"""
    try:
        return fetch_reports(symbol)
    except Exception as error:  # yfinance 的連線與格式錯誤沒有共同的類別
        print(f"{symbol} 最新的財報抓不到，沿用已存的紀錄：{error}")
        return reports_for(symbol)


def latest_chips(symbol, day):
    """到 day 為止的籌碼；來源連不上時沿用已存的紀錄，還沒公布時照樣可以預測。"""
    try:
        chips = fetch_chips(symbol, (day - CHIP_DAYS).date())
    except requests.RequestException:
        chips = chips_for(symbol)
    if day not in chips.index:
        print(f"{symbol} 沒有 {day:%Y-%m-%d} 的法人與融資融券資料，這次沒有納入")
    return chips


def latest_dispositions(day):
    """台股到執行當下的處置公告；來源連不上時沿用已存的紀錄。"""
    table = disposition.dispositions()
    for url in disposition.SOURCES:
        try:
            table = disposition.merged(table, disposition.fetch_dispositions(url, day - HELD_DAYS, pd.Timestamp.now()))
        except requests.RequestException as error:
            print(f"處置公告暫時抓不到，沿用已存的紀錄：{error}")
    return table


def typed_quotes(pairs):
    """指令中的「代號=漲跌幅%」，換成對數漲跌。"""
    moves = {name: np.log1p(float(percent) / 100) for name, percent in (pair.split("=") for pair in pairs)}
    return {INDEX if name == "TX" else name: move for name, move in moves.items()}


def taiwan_quotes(following, typed):
    """台股 following 開盤前的漲跌：期貨自動抓取，指令填的優先。"""
    try:
        live = futures_now(following)
    except requests.RequestException as error:
        print(f"期貨報價暫時抓不到：{error}")
        live = {}
    moves = live | typed
    if any(is_taiwan(name) for name in typed) and INDEX not in moves:
        raise ValueError("現在抓不到台指期；填台股個股的漲跌幅時，也要填台指期，例如 TX=0.8")
    return moves if INDEX in moves else {}


def past_quotes(symbol):
    """歷來的報價；來源連不上時沿用已存的紀錄。"""
    try:
        return fetch_quotes(symbol)
    except requests.RequestException as error:
        print(f"{symbol} 過去的報價抓不到，沿用已存的紀錄：{error}")
        return quotes_for(symbol)


def quotes_until(following, symbol, taiwan, fetch=past_quotes):
    """歷來的報價，最後一筆是 following 即將開盤的這一次；taiwan：依交易日讀取台股這一次的報價。"""
    past = fetch(symbol)
    if not is_taiwan(symbol):
        return past
    now = pd.DataFrame(dict(move=taiwan(following).get(symbol, np.nan)), [following])
    return pd.concat([past[past.index < following], now])


def others_quotes(market, following, taiwan, quotes):
    """今天開盤前各股的漲跌：台股用全部的期貨報價，美股抓主要股票與 ETF 的盤前價；大盤還沒有報價時不抓。"""
    if market == "TW":
        return taiwan(following)
    calendar = CFG["markets"][market]["calendar"]
    if following not in quotes(following, calendar).move.dropna().index:
        return {}
    names = list(dict.fromkeys([calendar, *np.load(live_path(market))["leaders"]]))
    with ThreadPoolExecutor(WORKERS) as pool:
        moves = dict(zip(names, pool.map(premarket_move, names)))
    return {name: move for name, move in moves.items() if np.isfinite(move)}


def peers_until(market, following, today):
    """每一檔依其他股票報價推估的跳空，最後一筆是 following；過去也只用今天有報價的股票，前後才一致。"""
    gaps = pd.read_parquet(gaps_path(market))
    gaps = gaps.reindex(gaps.index[gaps.index < following].append(pd.DatetimeIndex([following])))
    quotes = pd.DataFrame({name: quotes_for(name).move for name in today}).reindex(gaps.index)
    quotes.loc[following] = pd.Series(today, dtype=float)
    return peer_moves(gaps, quotes)


def opening_move(bars, following):
    """已經開盤時，開盤價相對前一個收盤的漲跌；還沒開盤是 NaN。"""
    return np.log(bars.open.reindex([following]) / bars.close.dropna().iloc[-1]).rename("open")


def inputs(symbol, load, states, quotes, peers, held):
    """最近一個收盤日的模型輸入，與換算價格需要的資訊；計算方式和訓練樣本相同。

    load：依代號讀取日 K；states：依市場讀取 overnight；quotes：依下一個交易日與代號讀取報價；
    peers：依市場與下一個交易日讀取其他股票推估的跳空；held：依收盤日讀取台股的處置公告。
    """
    market = "TW" if is_taiwan(symbol) else "US"
    following, state, late = states(market)
    frame = clean(load(symbol))
    frame = frame[frame.index <= state.index[-1]]
    day = frame.index[-1]
    peer = peers(market, following).reindex(columns=[symbol]).set_axis(["peer"], axis=1)
    now = quotes(following, symbol).join([peer, opening_move(load(symbol), following)], how="outer")
    chips = latest_chips(symbol, day) if STOCK.fullmatch(symbol) else chips_for(symbol)  # ETF 的買賣超多半是避險，不採用
    cases = disposition.of(symbol, held(day)) if market == "TW" else disposition.NOTHING
    x = features(frame, state, market, latest_reports(symbol), now, cases, late)
    saved = np.load(live_path(market))
    impact = effect(signals(frame, x, chips).iloc[-1].to_numpy(), saved["center"], saved["weights"])
    x = pd.concat([x.iloc[-1], pd.Series(impact, IMPACTS)])
    window = frame.iloc[-CONTEXT:]
    if len(window) < CONTEXT or window.segment.nunique() > 1 or x.isna().any():
        raise ValueError(f"{symbol} 近期連續行情不足 {CONTEXT} 日，無法預測")
    arrays = (window[FIELDS].to_numpy(np.float32), stamps(window.index), x.to_numpy(np.float32)[None], MARKETS.index(market))
    seen = {name: quotes(following, name).move.get(following, np.nan) for name in (CFG["markets"][market]["calendar"], symbol)}
    seen = {name: move for name, move in seen.items() if np.isfinite(move)}
    info = dict(symbol=symbol, day=day, close=window.close.iloc[-1], vol=np.exp(x.vol20), waiting=late, quotes=seen)
    return arrays, info | dict(opened=bool(x.open_known))


def bars_table(info, quantiles):
    """各預測日的中位數 K 線與收盤的 80% 區間。"""
    rows = {}
    for days, prices in snapshot.price_rows(info, quantiles, TARGETS, TAUS).items():
        row = {label: f"{prices[k]:,.2f}" for k, label in FIELD_NAMES.items() if k in prices}
        row["收盤80%區間"] = f"{prices['p10']:,.2f}～{prices['p90']:,.2f}"
        rows[f"+{days}日"] = row
    return pd.DataFrame(rows).T.fillna("")


def trend_table(chance):
    columns = [f"{h}日" for h in HORIZONS]
    index = ["上漲機率", "贏過同市場主要股票的機率"]
    return pd.DataFrame(chance.reshape(2, -1), index, columns).map("{:.0%}".format)


def infer(symbols, run, pairs=()):
    """命令列和儀表板共用一次推論流程。"""
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    load, device = functools.cache(recent), "cuda" if torch.cuda.is_available() else "cpu"
    model = restore(run, LIVE).to(device)  # 先讀權重：版本不合時不必等下載才知道
    taiwan = functools.cache(functools.partial(taiwan_quotes, typed=typed_quotes(pairs)))
    quotes = functools.cache(functools.partial(quotes_until, taiwan=taiwan))

    @functools.cache
    def peers(market, following):
        return peers_until(market, following, others_quotes(market, following, taiwan, quotes))

    states, held = functools.cache(functools.partial(overnight, load=load, quotes=quotes)), functools.cache(latest_dispositions)
    arrays, infos = zip(*(inputs(symbol, load, states, quotes, peers, held) for symbol in symbols))
    if settings(run)["opened"]:
        if early := [info["symbol"] for info in infos if not info["opened"]]:
            raise ValueError(f"還沒有 {'、'.join(early)} 或大盤今天的開盤價；開盤前請用 {CFG['live']} 版")
        infos = [info | dict(quotes={}) for info in infos]  # 這個版本只看開盤價，不看報價
    window, stamp, x, market = (torch.as_tensor(np.stack(part), device=device) for part in zip(*arrays))
    if x.shape[-1] != len(model.center):
        raise ValueError(f"{run} 的權重是用舊的輸入項目訓練的；請先重跑 panel 與 train")
    quantiles, chance = model.infer(window, stamp.long(), x, market)
    close = np.array([info["close"] if is_taiwan(info["symbol"]) and info["symbol"] != INDEX else np.nan for info in infos])
    vol, day = np.array([info["vol"] for info in infos]), np.array([info["day"] for info in infos], "datetime64[D]")
    quantiles = tradable(quantiles, close, vol, day, fund=np.array([not STOCK.fullmatch(info["symbol"]) for info in infos]))
    return list(zip(infos, quantiles, chance, strict=True))


def snapshots(results, run, version):
    if snapshot.revision(run) != version:
        raise ValueError("執行期間權重已更換，請重新執行")
    return [snapshot.make_snapshot(info, snapshot.price_rows(info, q, TARGETS, TAUS), up, run, version)
            for info, q, up in results]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("symbols", nargs="+", help="Yahoo 代號，例如 2330.TW、6488.TWO、AAPL")
    parser.add_argument("--quotes", nargs="+", default=[], metavar="代號=漲跌幅", help="自己填台股開盤前的漲跌幅，單位 %%，例如 8299.TWO=1.2")
    parser.add_argument("--run", default=CFG["live"], help="使用的模型版本")
    parser.add_argument("--export", type=Path, help="把每檔預測另存 JSON 至指定資料夾")
    args = parser.parse_args()
    version = snapshot.revision(args.run) if args.export else None
    results = infer(args.symbols, args.run, args.quotes)
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
        for doc in snapshots(results, args.run, version):
            content = snapshot.encode(doc)
            stamp = pd.Timestamp(doc["created_at"]).strftime("%Y%m%dT%H%M%S%fZ")
            path = args.export / f"{doc['symbol']}_{args.run}_{stamp}.json"
            with path.open("x", encoding="utf-8") as file:
                file.write(content)
            print(f"已匯出 {path}")
    for info, q, up in results:
        print(f"\n{info['symbol']}　{info['day']:%Y-%m-%d} 收盤 {info['close']:,.2f}")
        if not settings(args.run)["opened"]:
            print("開盤前報價：" + ("、".join(f"{n} {np.expm1(move):+.2%}" for n, move in info["quotes"].items()) or "沒有"))
            if info["opened"]:
                print("今天已經開盤，加上 --run opened 改從實際開盤價預測較準")
        if info["waiting"]:
            print(f"還在等其他市場：{'、'.join(info['waiting'])}；先用已經有的漲跌，之後再預測較準")
        print(bars_table(info, q).to_string())
        print(trend_table(up).to_string())


if __name__ == "__main__":
    main()
