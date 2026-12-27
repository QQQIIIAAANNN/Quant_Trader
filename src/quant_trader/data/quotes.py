"""開盤前最後的報價，與收盤前後的價格，都是對數漲跌。

索引是即將開盤的交易日：
move：開盤前的報價相對前一日收盤；age：美股這筆成交距 09:25 幾分鐘，越久越不可靠；futures：台股報價取自哪些期貨。
索引是剛收盤的交易日：
after：美股盤後最後一筆相對收盤；before：台股 13:25 收盤集合競價以前的最後一筆相對收盤。
settle：台股期貨 13:45 結算價相對前一次結算價，和現股到 13:30 的漲跌比較，就知道收盤後又走了多少。

台股：08:45 開盤的期貨。大盤用台指期；個股取標準與小型個股期貨的平均，只採用成交活絡的，冷門的第一筆成交常在現股開盤之後，等於偷看答案。
美股：美東 09:25 以前最後一筆盤前成交。近 60 個交易日取自 Yahoo 五分鐘線，2016 年起取自一分鐘行情，其餘以 Yahoo 小時線補上。
"""

import functools
from datetime import date

import numpy as np
import pandas as pd
import yfinance as yf

from quant_trader.data.minutes import AUCTION, SAME_INDEX, minute_bars, taiwan_before_close
from quant_trader.data.store import _safe_name
from quant_trader.data.taifex import INDEX_FUTURES, boards, opening_moves
from quant_trader.data.universe import CACHE, END, START, finmind

INDEX = "^TWII"
COLUMNS = ["move", "age", "futures", "after", "before", "settle"]
NOTHING = pd.DataFrame(index=pd.DatetimeIndex([]), columns=COLUMNS, dtype=float).astype(dict(futures=object))
MIN_CONTRACTS = 500  # 個股期貨近 20 日成交量中位數的下限（口）
ACTIVE = pd.Timedelta(days=7)  # 個股期貨最近這段期間還有達到下限，今天的報價才採用
PREMARKET, CUTOFF, OPEN, CLOSE, EVENING = (pd.Timedelta(f"{t}:00") for t in ("04:00", "09:25", "09:30", "16:00", "20:00"))  # 美東時間
HOURLY_CUTOFF = pd.Timedelta(hours=9)
WIDTH = {"1m": 1, "5m": 5, "1h": 29}  # 每根涵蓋幾分鐘；小時線標示 08:00 的盤前棒，事後查詢時實際收在 08:29
HOURLY_SPANS = ["730d", "2y"]  # 前者是交易日，將近三年；上市兩到三年的股票會被拒絕，改抓後者
MISMATCH = 0.03  # 分時線與日線的收盤差超過此值，代表資料有誤，或那段期間的代號屬於別家公司


@functools.cache
def futures_codes():
    """台股代號對應的期貨代碼；期貨的名稱是簡稱加上「期貨」，ETF 是「ETF期貨」，小型的前面再加「小型」。"""
    contracts, stocks = finmind("TaiwanFutOptDailyInfo"), finmind("TaiwanStockInfo")
    contracts = contracts[(contracts.type == "TaiwanFuturesDaily") & contracts.code.str.fullmatch("[A-Z]{2}F")]
    contracts = contracts.assign(stock=contracts.name.str.removeprefix("小型").str.removesuffix("期貨").str.removesuffix("ETF"))
    stocks = stocks.assign(stock=stocks.stock_name.str.replace("*", "", regex=False))  # 星號代表每股面額不是 10 元
    return stocks.merge(contracts, on="stock").groupby("stock_id").code.unique().map(list).to_dict()


def futures_of(symbol):
    return ["TX"] if symbol == INDEX else futures_codes().get(symbol.split(".")[0], [])


def is_taiwan(symbol):
    return symbol == INDEX or symbol.endswith((".TW", ".TWO"))


def futures_moves(rows):
    """日盤開盤價（move）與當天結算價（settle）相對前一日結算價，取當天成交量最大的合約。"""
    single = ~rows.contract_date.str.contains("/")  # 斜線是跨月價差單
    rows = rows[single & (rows.trading_session == "position") & (rows.volume > 0) & (rows.open > 0)]
    rows = rows.assign(date=pd.to_datetime(rows.date)).sort_values(["date", "volume"])
    usual = rows.groupby("date").volume.sum().rolling(20, min_periods=10).median().shift()
    main = rows.drop_duplicates("date", keep="last").set_index("date")
    settled = main.settlement_price.where(main.settlement_price > 0, main.close)
    prices = pd.DataFrame(dict(move=main.open, settle=settled))
    return np.log(prices.div(main.close - main.spread, axis=0))[usual >= MIN_CONTRACTS]


def futures_quotes(codes):
    """同一檔股票各期貨漲跌的平均。"""
    if not codes:
        return NOTHING
    found = {c: futures_moves(finmind("TaiwanFuturesDaily", data_id=c, start_date=str(START), end_date=str(date.today()))) for c in codes}
    move, settle = (pd.DataFrame({c: moves[name] for c, moves in found.items()}) for name in ("move", "settle"))
    return pd.DataFrame(dict(move=move.mean(axis=1), settle=settle.mean(axis=1), futures=move.notna().dot(move.columns + " ")))


def extended_moves(bars, daily, interval, cutoff=CUTOFF):
    """盤前與盤後最後一筆成交的漲跌；除息日的前收先扣掉股利。還沒開盤的那天，盤前取到最新一筆。

    bars：含盤前盤後的分時線；daily：同一分割基準、未還原股利的日線。
    """
    local = bars.index.tz_convert("America/New_York").tz_localize(None)
    day, time = local.normalize(), local - local.normalize()
    trades = pd.DataFrame(dict(price=bars.Close.to_numpy(), time=time))

    def last(begin, end):
        inside = (time >= begin) & (time < end)
        return trades[inside].groupby(day[inside]).last()

    usual, latest, traded, after = last(PREMARKET, cutoff), last(PREMARKET, OPEN), last(OPEN, CLOSE), last(CLOSE, EVENING)
    quote = latest[~latest.index.isin(traded.index)].combine_first(usual)
    days = daily.index.union(quote.index)
    close, paid = daily.Close.reindex(days).ffill(), daily.Dividends.reindex(days).fillna(0)
    same = np.log(traded.price.reindex(days) / close).abs() < MISMATCH
    move = np.log(quote.price / (close.shift() - paid)).where(same.shift(fill_value=False))
    age = ((CUTOFF - quote.time) / pd.Timedelta(minutes=1) - WIDTH[interval]).clip(lower=0).reindex(days).where(move.notna())
    return pd.DataFrame(dict(move=move, after=np.log(after.price / close).where(same), age=age)).dropna(how="all")


def today():
    """紐約的今天。當天的分時線要指定開始日期；只指定期間長度時，Yahoo 在盤前還不會給。"""
    return pd.Timestamp.now(tz="America/New_York").date()


def daily_bars(symbol):
    """未還原股利的日線，含股利與分割。"""
    daily = yf.Ticker(symbol).history(start=str(START), auto_adjust=False)
    return daily.set_index(daily.index.tz_localize(None).normalize())


def hourly_bars(ticker):
    """將近三年的小時線，含盤前盤後。"""
    spans = (ticker.history(interval="1h", period=span, prepost=True, auto_adjust=False) for span in HOURLY_SPANS)
    return next(filter(len, spans), NOTHING)


def yahoo_quotes(symbol):
    """近 60 個交易日的五分鐘線，與將近三年的小時線。"""
    ticker, daily = yf.Ticker(symbol), daily_bars(symbol)

    def history(**span):
        return ticker.history(interval="5m", prepost=True, auto_adjust=False, **span)

    def moves(bars, interval, cutoff):
        return extended_moves(bars, daily, interval, cutoff) if len(bars) else NOTHING

    recent, live = history(period="60d"), history(start=today())
    if len(live):
        recent = pd.concat([recent[recent.index < live.index[0]], live])
    return moves(recent, "5m", CUTOFF), moves(hourly_bars(ticker), "1h", HOURLY_CUTOFF)


def before_close(symbol):
    """台股近三年收盤集合競價以前的最後一筆；Yahoo 只在最近一天多給一根收盤價，要排除。"""
    hours = hourly_bars(yf.Ticker(symbol))
    if hours.empty:
        return NOTHING
    hours = hours.between_time("09:00", AUCTION, inclusive="left").tz_localize(None)
    move = np.log(hours.Close.groupby(hours.index.normalize()).last() / daily_bars(symbol).Close)
    return move[move.abs() < MISMATCH].to_frame("before")


@functools.cache
def taiwan_minutes():
    """由一分鐘行情換算的台股 before：[交易日, 代號]；全部股票只下載一次。"""
    path = CACHE / "taiwan_before_close.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        taiwan_before_close().to_parquet(path)
    moves = pd.read_parquet(path)
    return moves.where(moves.abs() < MISMATCH)


def minute_quotes(symbol):
    """由一分鐘行情換算的報價；美股每檔只下載一次，資料夾名稱帶截止時間（分鐘），改時間會重新換算。"""
    if is_taiwan(symbol):
        code = symbol.split(".")[0]
        return taiwan_minutes().reindex(columns=[code]).set_axis(["before"], axis=1).dropna()
    path = CACHE / f"minute_quotes_{CUTOFF.seconds // 60}" / f"{_safe_name(symbol)}.parquet"
    if not path.exists():
        source = SAME_INDEX.get(symbol, symbol)
        bars, daily, moves = minute_bars(source), daily_bars(source), NOTHING
        if len(bars):
            split = daily["Stock Splits"].where(daily["Stock Splits"] > 0, 1.0)
            later = split[::-1].cumprod()[::-1].shift(-1, fill_value=1.0)  # 之後才分割的倍數
            days = bars.index.tz_convert("America/New_York").tz_localize(None).normalize()
            moves = extended_moves(bars.assign(Close=bars.Close / later.reindex(days).to_numpy()), daily, "1m")
        path.parent.mkdir(parents=True, exist_ok=True)
        moves.to_parquet(path)
    return pd.read_parquet(path)


def premarket_move(symbol):
    """美股今天最後一筆盤前成交相對前一日收盤的漲跌；還沒有成交、已經開盤或抓不到時是 NaN。"""
    ticker = yf.Ticker(symbol)
    try:
        close = ticker.history(start=today(), interval="5m", prepost=True, auto_adjust=False).Close
        about = ticker.history_metadata
        opened = about["regularMarketTime"] >= about["currentTradingPeriod"]["regular"]["start"]
        return np.nan if opened or close.empty else np.log(close.iloc[-1] / about["regularMarketPrice"])
    except Exception:  # Yahoo 偶爾限流或缺資料；少幾檔不影響推估
        return np.nan


def futures_now(day):
    """台股 day 這天開盤前，大盤與期貨活絡的個股的漲跌；還沒有報價時是空的。"""
    now = pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None)
    if now.normalize() != day:
        return {}
    moves, since = opening_moves(boards(), now), quotes_for(INDEX).index.max() - ACTIVE
    names = [path.stem for path in path_of(INDEX).parent.glob("*.TW*.parquet")]
    used = {name: quotes_for(name).futures.dropna().loc[since:] for name in names}
    active = {INDEX: [INDEX_FUTURES]} | {name: codes.iloc[-1].split() for name, codes in used.items() if len(codes)}
    found = {name: [moves[code] for code in codes if code in moves] for name, codes in active.items()}
    return {name: float(np.mean(several)) for name, several in found.items() if several}


def fetch_quotes(symbol):
    """歷來的報價：新抓的加上先前存下的；台股只有設有期貨的才有 move 與 settle。"""
    if is_taiwan(symbol):
        return futures_quotes(futures_of(symbol)).combine_first(before_close(symbol)).combine_first(quotes_for(symbol))
    recent, rough = yahoo_quotes(symbol)
    return recent.combine_first(quotes_for(symbol)).combine_first(rough)


def path_of(symbol):
    """資料夾名稱帶台股期貨的成交量下限或美股的截止時間（分鐘），改了就會重新下載。"""
    folder = f"taiwan_quotes_{MIN_CONTRACTS}" if is_taiwan(symbol) else f"america_quotes_{CUTOFF.seconds // 60}"
    return CACHE / folder / f"{_safe_name(symbol)}.parquet"


def quotes_for(symbol):
    """只讀快取；沒有資料回傳空表。"""
    path = path_of(symbol)
    return pd.read_parquet(path).reindex(columns=COLUMNS) if path.exists() else NOTHING


def update_quotes(symbol):
    """行情快照終日之後還沒更新過才重抓。"""
    path = path_of(symbol)
    if path.exists() and date.fromtimestamp(path.stat().st_mtime) > END:
        return
    moves = minute_quotes(symbol).combine_first(fetch_quotes(symbol))
    path.parent.mkdir(parents=True, exist_ok=True)
    moves.rename_axis("date").to_parquet(path)
