import numpy as np
import pandas as pd

from quant_trader.data import quotes


def futures(day, **values):
    row = dict(date=day, contract_date="202401", open=101.0, close=99.0, spread=-1.0, settlement_price=98.0, volume=5000)
    return row | dict(trading_session="position") | values


def test_futures_use_the_busiest_day_session_contract():
    days = [f"{d:%Y-%m-%d}" for d in pd.bdate_range("2024-01-01", periods=12)]
    rows = [futures(day) for day in days[:-1]] + [futures(days[-1], settlement_price=0.0)]
    rows += [futures(day, contract_date="202402", open=500.0, volume=10) for day in days]
    rows += [futures(day, contract_date="202401/202402", open=700.0, volume=9e6) for day in days]
    rows += [futures(day, open=900.0, volume=9e6, trading_session="after_market") for day in days]
    moves = quotes.futures_moves(pd.DataFrame(rows))
    assert len(moves) == 2  # 前 10 天還不知道平常的成交量
    np.testing.assert_allclose(moves.move, np.log(101 / 100))
    np.testing.assert_allclose(moves.settle, np.log([98 / 100, 99 / 100]))  # 沒有結算價時用收盤價


def test_quiet_futures_are_ignored():
    days = [f"{d:%Y-%m-%d}" for d in pd.bdate_range("2024-01-01", periods=30)]
    rows = pd.DataFrame([futures(day, volume=quotes.MIN_CONTRACTS - 1) for day in days])
    assert quotes.futures_moves(rows).empty


def test_each_stock_finds_its_standard_and_small_futures(monkeypatch):
    kind = "TaiwanFuturesDaily"
    contracts = [
        ("CDF", kind, "台積電期貨"), ("QFF", kind, "小型台積電期貨"), ("LXF", kind, "國巨期貨"), ("NYF", kind, "元大台灣50ETF期貨"),
        ("CDO", "TaiwanOptionDaily", "台積電選擇權"), ("TXF", kind, "臺股期貨"),
    ]  # fmt: skip
    stocks = [("2330", "台積電"), ("2330", "台積電"), ("2327", "國巨*"), ("9999", "沒有期貨"), ("0050", "元大台灣50")]
    tables = dict(
        TaiwanFutOptDailyInfo=pd.DataFrame(contracts, columns=["code", "type", "name"]),
        TaiwanStockInfo=pd.DataFrame(stocks, columns=["stock_id", "stock_name"]),
    )
    monkeypatch.setattr(quotes, "finmind", tables.get)
    monkeypatch.setattr(quotes, "futures_codes", quotes.futures_codes.__wrapped__)
    assert quotes.futures_codes() == {"2330": ["CDF", "QFF"], "2327": ["LXF"], "0050": ["NYF"]}
    assert quotes.futures_of(quotes.INDEX) == ["TX"]


def test_active_futures_of_a_stock_are_averaged(monkeypatch):
    days = pd.bdate_range("2024-01-01", periods=3)
    moves = dict(CDF=pd.DataFrame(dict(move=[0.01, 0.02], settle=0.01), days[:2]), QFF=pd.DataFrame(dict(move=[0.04, 0.05], settle=0.03), days[1:]))
    monkeypatch.setattr(quotes, "finmind", lambda dataset, data_id, **_: data_id)
    monkeypatch.setattr(quotes, "futures_moves", moves.get)
    found = quotes.futures_quotes(["CDF", "QFF"])
    np.testing.assert_allclose(found.move, [0.01, 0.03, 0.05])
    np.testing.assert_allclose(found.settle, [0.01, 0.02, 0.03])
    assert found.futures.str.split().tolist() == [["CDF"], ["CDF", "QFF"], ["QFF"]]


def minutes(prices):
    index = pd.DatetimeIndex(list(prices), tz="America/New_York")
    return pd.DataFrame(dict(Close=list(prices.values())), index=index, dtype=float)


def daily(closes, **events):
    index = pd.DatetimeIndex(list(closes))
    frame = pd.DataFrame({"Close": list(closes.values()), "Dividends": 0.0, "Stock Splits": 0.0}, index=index)
    for name, (day, value) in events.items():
        frame.loc[day, {"dividend": "Dividends", "split": "Stock Splits"}[name]] = value
    return frame


def test_extended_moves_start_from_the_official_close():
    bars = minutes({
        "2024-01-04 15:59": 99.9, "2024-01-04 16:00": 100.0, "2024-01-04 19:30": 103.0, "2024-01-04 20:00": 500.0,
        "2024-01-05 04:00": 90.0, "2024-01-05 09:24": 101.0, "2024-01-05 09:25": 150.0,  # 09:25 以後不採用
        "2024-01-05 09:30": 102.0, "2024-01-05 15:59": 104.0,
        "2024-01-08 07:00": 105.0, "2024-01-08 09:27": 106.0,  # 今天還沒開盤：取最新一筆
    })  # fmt: skip
    closes = daily({"2024-01-04": 100.0, "2024-01-05": 104.0}, dividend=("2024-01-05", 1.0))
    moves = quotes.extended_moves(bars, closes, "1m")
    assert moves.index.tolist() == [pd.Timestamp(day) for day in ("2024-01-04", "2024-01-05", "2024-01-08")]
    np.testing.assert_allclose(moves.move, [np.nan, np.log(101 / 99), np.log(106 / 104)])
    np.testing.assert_allclose(moves.after, [np.log(1.03), np.nan, np.nan])
    np.testing.assert_allclose(moves.age, [np.nan, 0, 0])


def test_age_counts_the_minutes_without_trades():
    prices = {"2024-01-04 15:59": 100.0, "2024-01-05 08:00": 101.0, "2024-01-05 15:59": 100.0}
    closes = daily({"2024-01-04": 100.0, "2024-01-05": 100.0})
    ages = {interval: quotes.extended_moves(minutes(prices), closes, interval).age.iloc[0] for interval in quotes.WIDTH}
    assert ages == {"1m": 84, "5m": 80, "1h": 56}


def test_todays_premarket_trades_are_added_to_the_recent_bars(monkeypatch):
    past = minutes({"2024-01-04 15:59": 100.0, "2024-01-05 09:10": 101.0, "2024-01-05 15:59": 100.0, "2024-01-08 04:00": 90.0})
    live = minutes({"2024-01-08 04:00": 102.0, "2024-01-08 08:00": 103.0})

    class Ticker:
        def __init__(self, symbol):
            self.symbol = symbol

        def history(self, interval, period=None, **_):
            return past.iloc[:0] if interval == "1h" else past if period else live

    monkeypatch.setattr(quotes.yf, "Ticker", Ticker)
    monkeypatch.setattr(quotes, "daily_bars", lambda symbol: daily({"2024-01-04": 100.0, "2024-01-05": 100.0}))
    recent, rough = quotes.yahoo_quotes("AAPL")
    np.testing.assert_allclose(recent.move.dropna(), np.log([1.01, 1.03]))
    assert rough.empty


def test_live_premarket_moves_start_from_the_last_regular_close(monkeypatch):
    start = pd.Timestamp("2024-01-05 09:30", tz="America/New_York")

    class Ticker:
        def __init__(self, traded):
            session = dict(regular=dict(start=start))
            self.history_metadata = dict(currentTradingPeriod=session, regularMarketTime=traded, regularMarketPrice=100.0, chartPreviousClose=90.0)

        def history(self, **_):
            return minutes({"2024-01-05 08:00": 101.0, "2024-01-05 09:10": 102.0})

    def ask(traded):
        monkeypatch.setattr(quotes.yf, "Ticker", lambda symbol: Ticker(traded))
        return quotes.premarket_move("AAPL")

    np.testing.assert_allclose(ask(start - pd.Timedelta(hours=17)), np.log(1.02))
    assert np.isnan(ask(start + pd.Timedelta(minutes=5)))  # 已經開盤


def test_days_of_another_company_are_dropped():
    bars = minutes({f"2024-01-0{day} {time}": 40.0 for day in (4, 5) for time in ("08:00", "15:59", "17:00")})
    assert quotes.extended_moves(bars, daily({"2024-01-04": 17.0, "2024-01-05": 17.5}), "1m").empty


def test_minute_history_is_put_on_the_split_basis_and_read_once(tmp_path, monkeypatch):
    monkeypatch.setattr(quotes, "CACHE", tmp_path)
    bars = minutes({"2024-01-04 15:59": 400.0, "2024-01-04 18:00": 404.0, "2024-01-05 08:00": 102.0, "2024-01-05 15:59": 103.0})
    monkeypatch.setattr(quotes, "minute_bars", lambda symbol: bars)
    monkeypatch.setattr(quotes, "daily_bars", lambda symbol: daily({"2024-01-04": 100.0, "2024-01-05": 103.0}, split=("2024-01-05", 4.0)))
    first = quotes.minute_quotes("AAPL")
    np.testing.assert_allclose(first.after.iloc[0], np.log(1.01))
    np.testing.assert_allclose(first.move.iloc[1], np.log(1.02))
    monkeypatch.setattr(quotes, "minute_bars", None)
    pd.testing.assert_frame_equal(quotes.minute_quotes("AAPL"), first)


def test_better_sources_win_and_old_quotes_are_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(quotes, "CACHE", tmp_path)
    monkeypatch.setattr(quotes, "END", pd.Timestamp("2100-01-01").date())  # 永遠當作需要更新
    days = pd.date_range("2024-01-01", periods=5)

    def table(value, first, last):
        return pd.DataFrame(dict(move=value, after=value), index=days[first:last])

    monkeypatch.setattr(quotes, "minute_quotes", lambda symbol: table(1.0, 0, 2))
    monkeypatch.setattr(quotes, "yahoo_quotes", lambda symbol: (table(2.0, 3, 4), table(3.0, 0, 5)))
    quotes.update_quotes("AAPL")
    assert quotes.quotes_for("AAPL").move.tolist() == [1, 1, 3, 2, 3]
    monkeypatch.setattr(quotes, "yahoo_quotes", lambda symbol: (table(4.0, 4, 5), quotes.NOTHING))
    quotes.update_quotes("AAPL")
    assert quotes.quotes_for("AAPL").after.tolist() == [1, 1, 3, 2, 4]
    assert quotes.quotes_for("MSFT").empty


def test_taiwan_price_before_the_closing_auction(monkeypatch):
    prices = {"2024-01-04 12:00": 98.0, "2024-01-04 13:00": 99.0, "2024-01-05 13:00": 101.0, "2024-01-05 13:30": 100.0, "2024-01-08 13:00": 40.0}
    hours = pd.DataFrame(dict(Close=list(prices.values())), pd.DatetimeIndex(list(prices), tz="Asia/Taipei"))
    monkeypatch.setattr(quotes.yf, "Ticker", lambda symbol: None)
    monkeypatch.setattr(quotes, "hourly_bars", lambda ticker: hours)
    monkeypatch.setattr(quotes, "daily_bars", lambda symbol: daily(dict.fromkeys(("2024-01-04", "2024-01-05", "2024-01-08"), 100.0)))
    moves = quotes.before_close("2330.TW")
    np.testing.assert_allclose(moves.before, np.log([0.99, 1.01]))  # 不用 13:30 的收盤價；1/8 差太多，資料有誤
    monkeypatch.setattr(quotes, "hourly_bars", lambda ticker: hours.iloc[:0])
    assert quotes.before_close("2330.TW").empty


def test_taiwan_quotes_combine_futures_and_minutes(tmp_path, monkeypatch):
    days = pd.bdate_range("2024-01-01", periods=4)
    monkeypatch.setattr(quotes, "CACHE", tmp_path)
    monkeypatch.setattr(quotes, "END", pd.Timestamp("2100-01-01").date())
    monkeypatch.setattr(quotes, "taiwan_minutes", lambda: pd.DataFrame({"2330": [0.1, 0.2, np.nan, np.nan]}, days))
    monkeypatch.setattr(quotes, "before_close", lambda symbol: pd.DataFrame(dict(before=[0.3, 0.4]), days[1:3]))
    monkeypatch.setattr(quotes, "futures_of", {"2330.TW": ["CDF"], "1101.TW": []}.get)
    monkeypatch.setattr(quotes, "finmind", lambda *_, **__: None)
    monkeypatch.setattr(quotes, "futures_moves", lambda _: pd.DataFrame(dict(move=0.5, settle=0.6), days[2:]))
    for symbol in ("2330.TW", "1101.TW"):
        quotes.update_quotes(symbol)
    known, none = quotes.quotes_for("2330.TW"), quotes.quotes_for("1101.TW")
    np.testing.assert_allclose(known.before, [0.1, 0.2, 0.4, np.nan])
    np.testing.assert_allclose(known.settle, [np.nan, np.nan, 0.6, 0.6])
    assert none.before.tolist() == [0.3, 0.4] and none.move.isna().all()
    monkeypatch.setattr(quotes, "before_close", lambda symbol: quotes.NOTHING)
    np.testing.assert_allclose(quotes.fetch_quotes("2330.TW").before, known.before)  # 新抓的沒有，仍保留先前存下的
