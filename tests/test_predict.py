from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests

pytest.importorskip("torch")

from helpers import bars, quoted, reported  # noqa: E402
from quant_trader.config import FORECAST as CFG  # noqa: E402
from quant_trader.data import chips, disposition  # noqa: E402
from quant_trader.data.quotes import INDEX  # noqa: E402
from quant_trader.forecast import panel, predict  # noqa: E402
from quant_trader.forecast.features import OPENED, clean, features, market_state  # noqa: E402
from quant_trader.forecast.impact import IMPACTS, effect, signals  # noqa: E402
from quant_trader.forecast.peers import peer_moves  # noqa: E402

REPORTS = reported("2010-07-20T21:00:00Z", "2010-10-20T21:00:00Z", "2011-01-20T21:00:00Z", "2011-07-18T21:00:00Z")


@pytest.mark.parametrize("opened", [False, True])
def test_live_inputs_equal_the_training_sample(monkeypatch, tmp_path, opened):
    settings, today = CFG["markets"]["US"], 400
    names = ["AAPL", settings["calendar"], *settings["closes"], *settings["opens"]]
    full = {name: bars(seed) for seed, name in enumerate(names)}
    following = full["AAPL"].index[today + 1]

    def known(name):
        """今天收盤後看得到的行情：亞股多一天，歐股多一個開盤價；開盤後個股與大盤也多一個開盤價。"""
        started = settings["opens"] + ["AAPL", settings["calendar"]] * opened
        frame = full[name].iloc[: today + 1 + (name in settings["closes"] + started)].copy()
        if name in started:
            frame.loc[following, ["high", "low", "close", "volume"]] = np.nan
        return frame

    moves = {name: quoted(full[name], first=200) for name in ("AAPL", settings["calendar"])}
    peers = moves["AAPL"][["peer"]].set_axis(["AAPL"], axis=1)
    monkeypatch.setattr(predict, "next_session", lambda market, last: following)
    monkeypatch.setattr(predict, "fetch_reports", lambda symbol: REPORTS)
    rng = np.random.default_rng(0)
    known_chips = pd.DataFrame(rng.uniform(1, 1e6, (len(full["AAPL"]), chips.NOTHING.shape[1])), full["AAPL"].index, chips.NOTHING.columns)
    monkeypatch.setattr(predict, "chips_for", lambda _: known_chips[: full["AAPL"].index[today]])

    frame = clean(full["AAPL"])
    whole = features(frame, market_state("US", full.get, quotes=moves.get), "US", REPORTS, moves["AAPL"], disposition.NOTHING)
    whole[OPENED] *= opened  # 開盤前看不到開盤價
    signal = signals(frame, whole, known_chips).iloc[today].to_numpy()
    latest = dict(center=np.full(len(signal), 0.5), weights=rng.normal(0, 1, (len(signal), len(IMPACTS))))
    np.savez(tmp_path / "live.npz", **latest)
    monkeypatch.setattr(predict, "live_path", lambda _: tmp_path / "live.npz")

    def quotes(_, name):
        return moves[name][:following].drop(columns=["peer", "open"])

    states = partial(predict.overnight, load=known, quotes=quotes)
    (window, stamp, x, market), info = predict.inputs("AAPL", known, states, quotes, lambda *_: peers[:following], held=None)  # 美股沒有處置
    rows, *_ = panel.samples(frame, whole)
    assert today in rows and info["day"] == frame.index[today] and predict.MARKETS[market] == "US"
    assert info["waiting"] == [] and list(info["quotes"]) == [settings["calendar"], "AAPL"]
    assert whole.quote_own.iloc[today] == 1 and info["opened"] == opened
    np.testing.assert_allclose(x[0], [*whole.iloc[today], *effect(signal, **latest)], rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(window, frame[panel.FIELDS].iloc[today + 1 - panel.CONTEXT : today + 1].to_numpy(np.float32))
    np.testing.assert_array_equal(stamp, panel.stamps(frame.index[today + 1 - panel.CONTEXT : today + 1]))


def fake_model(monkeypatch, inputs, **opened):
    """假的模型與輸入；模型是用 inputs 個輸入項目訓練的，現在每檔有 1 個。opened：各檔是否已經開盤。"""
    basic = dict(day=pd.Timestamp("2026-12-24"), close=100.3, vol=0.02)
    infos = {s: basic | dict(symbol=s, opened=now, quotes={s: 0.01} if now else {}) for s, now in opened.items()}

    def infer(window, *_):
        return np.zeros((len(window), len(panel.TARGETS), len(predict.TAUS))), np.zeros((len(window), 6))

    model = SimpleNamespace(center=np.zeros(inputs), infer=infer)
    monkeypatch.setattr(predict, "inputs", lambda symbol, *_: ((np.zeros(1),) * 4, infos[symbol]))
    monkeypatch.setattr(predict, "restore", lambda *_: SimpleNamespace(to=lambda _: model))


def test_opened_version_waits_for_the_opening_price(monkeypatch):
    fake_model(monkeypatch, inputs=1, AAPL=True, NVDA=False)
    monkeypatch.setitem(CFG["runs"], "after", dict(opened=True))
    assert predict.infer(["AAPL"], "after")[0][0]["quotes"] == {} and predict.infer(["AAPL"], "features")[0][0]["quotes"]
    with pytest.raises(ValueError, match="NVDA"):
        predict.infer(["AAPL", "NVDA"], "after")


def test_only_taiwan_stocks_are_moved_to_the_exchange_steps(monkeypatch):
    names = ["2330.TW", "8299.TWO", "0050.TW", "AAPL"]
    fake_model(monkeypatch, 1, **dict.fromkeys(names, False))
    tomorrow = [info["close"] * np.exp(q[0, 0] * info["vol"]) for info, q, _ in predict.infer(names, "features")]
    np.testing.assert_allclose(tomorrow, [100.5, 100.5, 100.3, 100.3])


def test_weights_trained_on_other_inputs_are_refused(monkeypatch):
    fake_model(monkeypatch, inputs=2, AAPL=False)
    with pytest.raises(ValueError, match="train"):
        predict.infer(["AAPL"], "features")


def test_chips_fall_back_to_the_saved_ones(monkeypatch, capsys):
    friday, monday = pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-08")
    saved = pd.DataFrame(dict(foreign=1.0), [friday])
    asked = []
    monkeypatch.setattr(predict, "fetch_chips", lambda symbol, since: asked.append(since) or saved)
    assert predict.latest_chips("2330.TW", friday) is saved and not capsys.readouterr().out
    assert (friday.date() - asked[0]).days == predict.CHIP_DAYS.days

    def refuse(*_):
        raise predict.requests.ConnectionError

    monkeypatch.setattr(predict, "fetch_chips", refuse)
    monkeypatch.setattr(predict, "chips_for", lambda _: saved)
    assert predict.latest_chips("2330.TW", monday) is saved and "2024-01-08" in capsys.readouterr().out


def test_dispositions_use_every_exchange_that_answers(monkeypatch, capsys):
    day, cases = pd.Timestamp("2026-12-18"), ("2026-12-18", "2026-12-21", "2026-12-30", 20)
    fresh = pd.DataFrame([("3259", *cases)], columns=list(disposition.TYPES)).astype(disposition.TYPES)
    refused, answers = disposition.SOURCES

    def fetch(url, since, until):
        if url == refused:
            raise predict.requests.HTTPError
        assert since < day < until
        return fresh

    monkeypatch.setattr(predict.disposition, "dispositions", lambda: fresh.assign(code="2330"))
    monkeypatch.setattr(predict.disposition, "fetch_dispositions", fetch)
    assert list(predict.latest_dispositions(day).code) == ["2330", "3259"] and "沿用" in capsys.readouterr().out


def test_taiwan_quotes_come_from_futures_and_the_command(monkeypatch):
    friday, monday = pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-08")
    monkeypatch.setattr(predict, "futures_now", lambda day: {INDEX: np.log(1.008), "2330.TW": 0.03, "2454.TW": 0.02})
    history = pd.DataFrame(dict(move=[0.01, 0.5], before=0.02), [friday, monday])

    def taiwan(day):
        return predict.taiwan_quotes(day, predict.typed_quotes(["2330.TW=-1.2", "8299.TWO=2"]))

    def last(symbol):
        moves = predict.quotes_until(monday, symbol, taiwan, lambda _: history).move
        return moves.index[-1], moves.iloc[-1], len(moves)

    assert last(INDEX) == (monday, pytest.approx(np.log(1.008)), 2)
    assert last("2330.TW") == (monday, pytest.approx(np.log(0.988)), 2)  # 填的優先
    assert last("AAPL") == (monday, 0.5, 2)
    waiting = predict.quotes_until(monday, "2317.TW", taiwan, lambda _: history)  # 沒有今天的報價，仍看得到收盤前後的價格
    assert waiting.before.tolist()[0] == 0.02 and np.isnan(waiting.move.iloc[-1])
    assert predict.others_quotes("TW", monday, taiwan, None) == taiwan(monday)


def test_taiwan_stock_quotes_need_the_index(monkeypatch):
    def refuse(_):
        raise predict.requests.ConnectionError

    monkeypatch.setattr(predict, "futures_now", refuse)
    typed = predict.typed_quotes
    assert predict.taiwan_quotes(None, {}) == {}
    assert list(predict.taiwan_quotes(None, typed(["TX=0.8", "2330.TW=1.2"]))) == [INDEX, "2330.TW"]
    with pytest.raises(ValueError):
        predict.taiwan_quotes(None, typed(["2330.TW=1.2"]))


def test_peers_use_only_the_stocks_quoted_today(monkeypatch, tmp_path):
    days = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(0)
    market = rng.normal(0, 0.01, (300, 1))
    gaps = pd.DataFrame(market + rng.normal(0, 0.003, (300, 60)), days, [f"S{i}" for i in range(60)], dtype=np.float32)
    gaps.iloc[:-1].to_parquet(tmp_path / "gaps.parquet")  # 今天還沒開盤
    monkeypatch.setattr(predict, "gaps_path", lambda _: tmp_path / "gaps.parquet")
    monkeypatch.setattr(predict, "quotes_for", lambda name: pd.DataFrame(dict(move=gaps[name].iloc[:-1])))
    out = predict.peers_until("US", days[-1], {name: float(gaps[name].iloc[-1]) for name in ("S1", "S2", "S3")})
    expected = peer_moves(gaps, gaps[["S1", "S2", "S3"]])
    assert out.index[-1] == days[-1] and np.isfinite(out.iloc[-1]).all()
    np.testing.assert_allclose(out.iloc[-1], expected.iloc[-1], rtol=1e-5)
    assert predict.peers_until("US", days[-1], {}).isna().to_numpy().all()


def test_saved_quotes_are_used_when_the_source_refuses(monkeypatch, capsys):
    saved = pd.DataFrame(dict(move=[0.01]), index=[pd.Timestamp("2024-01-05")])

    def refuse(_):
        raise requests.HTTPError("402")

    monkeypatch.setattr(predict, "fetch_quotes", refuse)
    monkeypatch.setattr(predict, "quotes_for", dict([("2330.TW", saved)]).get)
    assert predict.past_quotes("2330.TW") is saved and "402" in capsys.readouterr().out


def test_us_quotes_are_fetched_only_after_premarket_trading_begins(monkeypatch, tmp_path):
    today = pd.Timestamp("2024-01-08")
    np.savez(tmp_path / "live.npz", leaders=np.array(["AAPL", "NVDA"]))
    monkeypatch.setattr(predict, "live_path", lambda _: tmp_path / "live.npz")
    monkeypatch.setattr(predict, "premarket_move", dict(SPY=0.01, AAPL=0.02, NVDA=np.nan).get)

    def ask(day):
        return predict.others_quotes("US", today, None, lambda *_: pd.DataFrame(dict(move=0.01), index=[day]))

    assert ask(today) == dict(SPY=0.01, AAPL=0.02)
    assert ask(pd.Timestamp("2024-01-05")) == {}


def test_markets_that_will_still_trade_are_listed():
    def waiting(day, following, until):
        """到 until 為止，各市場每個平日都有行情。"""
        bars = pd.DataFrame(1.0, pd.bdate_range("2024-01-01", until), ["open", "close"])
        return predict.waiting("TW", pd.Timestamp(day), pd.Timestamp(following), lambda _: bars)

    closes, opens = (CFG["markets"]["TW"][name] for name in ("closes", "opens"))
    assert waiting("2024-01-04", "2024-01-05", "2024-01-05") == []
    assert waiting("2024-01-04", "2024-01-05", "2024-01-04") == opens
    assert waiting("2024-01-04", "2024-01-05", "2024-01-03") == closes + opens
    assert waiting("2024-01-05", "2024-01-08", "2024-01-05") == opens[1:]  # 日本 1 月 8 日休市
    assert waiting("2024-07-04", "2024-07-05", "2024-07-03") == opens  # 美國 7 月 4 日休市
    assert waiting("2024-02-05", "2024-02-15", "2024-02-08") == closes + opens  # 台股春節，美股還有幾天要走


def test_unfinished_markets_use_their_latest_price(monkeypatch):
    day, closed = pd.Timestamp("2024-01-04"), pd.DataFrame(dict(close=[90.0, 100.0]), pd.DatetimeIndex(["2024-01-02", "2024-01-03"]))
    asked = []

    def ticker(name):
        def history(start, **_):
            asked.append((name, start))
            return pd.DataFrame(dict(Close=[101.0, 102.0] if name == "SPY" else []))
        return SimpleNamespace(history=history)

    monkeypatch.setattr(predict.yf, "Ticker", ticker)
    moves = predict.moves_so_far("TW", day, ["SPY", "SMH", "^N225"], lambda _: closed)
    assert moves == dict(SPY=pytest.approx(np.log(1.02)))  # SMH 還沒有成交
    assert sorted(asked) == [("SMH", day), ("SPY", day)]


def yahoo(monkeypatch, start, end, daily, hourly, **volume):
    """假的 Yahoo；報價是 end 時的收盤 10，當日高低為 11 與 9。"""
    quote = dict(regularMarketTime=end, regularMarketDayHigh=11.0, regularMarketDayLow=9.0, regularMarketPrice=10.0)
    quote |= volume | dict(currentTradingPeriod=dict(regular=dict(start=start, end=end)))
    ticker = SimpleNamespace(history=lambda interval="1d", **_: daily if interval == "1d" else hourly, history_metadata=quote)
    monkeypatch.setattr(predict.yf, "Ticker", lambda _: ticker)


def quotes(index, value=8.0):
    return pd.DataFrame(value, index=index, columns=["Open", "High", "Low", "Close", "Adj Close", "Volume"])


def test_unfinished_session_keeps_only_its_open(monkeypatch):
    start = pd.Timestamp.now(tz="America/New_York").normalize()
    days = pd.DatetimeIndex([start - pd.Timedelta(days=1), start])
    yahoo(monkeypatch, start, start.replace(hour=23, minute=59, second=59), quotes(days), quotes(days))
    frame = predict.recent("AAPL")
    assert frame.open.tolist() == [8, 8] and frame.close.isna().tolist() == [False, True]


def test_missing_days_are_filled_from_hours_and_the_closing_quote(monkeypatch):
    start, end = (pd.Timestamp(f"2024-01-05 {t}", tz="America/New_York") for t in ("09:30", "16:00"))
    daily = quotes(pd.date_range(end=start.normalize(), periods=4))
    daily["Adj Close"] = 4.0  # 之後配過息，還原價是原價的一半
    daily.iloc[[1, 3]] = np.nan
    hourly = quotes(pd.date_range(start - pd.Timedelta(days=3), end, freq="1h"), 9.5)
    yahoo(monkeypatch, start, end, daily, hourly, regularMarketVolume=500)
    frame = predict.recent("AAPL")
    assert frame.index.tolist() == pd.date_range("2024-01-02", periods=4).tolist()
    assert frame.close.tolist() == [4.0, 4.75, 4.0, 5.0]
    assert frame.iloc[-1].tolist() == [4.75, 5.5, 4.5, 5.0, 500.0]

    yahoo(monkeypatch, start, end, daily, hourly)  # 部分指數的報價沒有成交量
    assert predict.recent("^BSESN").close.iloc[-1] == 5.0


def test_taiwan_stocks_and_funds_check_the_next_ex_dividend_day(monkeypatch):
    start, end = (pd.Timestamp(f"2024-01-05 {t}", tz="Asia/Taipei") for t in ("09:00", "13:30"))
    daily, asked = quotes(pd.date_range(end=start.normalize(), periods=4)), []
    yahoo(monkeypatch, start, end, daily.assign(**{"Dividends": 0.0, "Stock Splits": 0.0}), daily)
    monkeypatch.setattr(predict, "from_reference", lambda symbol, bars, adjusted: asked.append(symbol))
    for symbol in ("2330.TW", "00631L.TW", INDEX, "SPY"):
        predict.recent(symbol)
    assert asked == ["2330.TW", "00631L.TW"]


def test_prices_start_from_the_reference_price_before_an_ex_dividend_day(monkeypatch, capsys):
    friday, monday = pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-08")
    today = pd.DataFrame(dict(open=96.0), [monday])  # 已經開盤
    frame = pd.concat([pd.DataFrame(dict(open=99.0, high=101.0, low=98.0, close=100.0), [friday]), today])
    days = pd.DatetimeIndex([friday, monday], tz="Asia/Taipei")
    monkeypatch.setattr(predict, "reference_ratio", lambda symbol, close, day: 0.95 if (close, day) == (100, monday) else 1)
    out = predict.from_reference("2330.TW", frame.copy(), pd.Series(False, days))
    assert out.loc[friday].tolist() == pytest.approx([94.05, 95.95, 93.1, 95]) and out.open[monday] == 96
    assert "95.00" in capsys.readouterr().out
    pd.testing.assert_frame_equal(predict.from_reference("2330.TW", frame.copy(), pd.Series([False, True], days)), frame)  # Yahoo 已經調整

    def refuse(*_):
        raise predict.requests.ConnectionError

    monkeypatch.setattr(predict, "reference_ratio", refuse)
    pd.testing.assert_frame_equal(predict.from_reference("2330.TW", frame.copy(), pd.Series(False, days)), frame)
    assert "2330.TW" in capsys.readouterr().out


def test_prediction_continues_without_the_report_source(monkeypatch):
    def refuse(*_):
        raise predict.requests.ConnectionError

    monkeypatch.setattr(predict, "fetch_reports", refuse)
    monkeypatch.setattr(predict, "reports_for", {"AAPL": REPORTS}.get)
    assert predict.latest_reports("AAPL") is REPORTS
