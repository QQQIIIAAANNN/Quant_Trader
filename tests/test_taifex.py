import numpy as np
import pandas as pd

from quant_trader.data import quotes, taifex

DAY = pd.Timestamp("2024-01-05")


def row(symbol, **values):
    """網站回傳的欄位都是文字，沒有值時是空字串。"""
    fields = dict(CDate="20240105", CTime="084502", COpenPrice="102", CLastPrice="103", CTestPrice="101", CTestTime="084455", CRefPrice="100")
    return fields | dict(SymbolID=symbol, CTotalVolume="500") | values


def test_the_latest_price_before_the_stocks_open_is_used():
    quiet = dict(CTime="", COpenPrice="", CLastPrice="", CTotalVolume="")
    waiting = pd.DataFrame([row("TXFA7-F", **quiet) | dict(CTestTime="083510"), row("CDFA7-F", **quiet) | dict(CTestTime="", CTestPrice="")])
    traded = pd.DataFrame([row("TXFA7-F"), row("TXFB7-F", CLastPrice="150", CTotalVolume="9"), row("CDF-S", CLastPrice="150")])

    def moves(rows, clock):
        return taifex.opening_moves(rows, pd.Timestamp(f"2024-01-05 {clock}"))

    np.testing.assert_allclose(moves(waiting, "08:36")["TXF"], np.log(1.01))
    assert list(moves(waiting, "08:36")) == ["TXF"]
    np.testing.assert_allclose(moves(traded, "08:50")["TXF"], np.log(1.03))
    np.testing.assert_allclose(moves(traded, "10:00")["TXF"], np.log(1.02))
    assert list(moves(traded, "08:50")) == ["TXF"]  # 現貨不算
    assert moves(traded, "08:32") == {}  # 前一天留下的時間
    assert taifex.opening_moves(traded, pd.Timestamp("2024-01-08 08:50")) == {}


def test_only_active_futures_count(tmp_path, monkeypatch):
    monkeypatch.setattr(quotes, "CACHE", tmp_path)
    monkeypatch.setattr(quotes, "boards", lambda: None)
    monkeypatch.setattr(quotes, "opening_moves", lambda rows, now: dict(TXF=0.01, CDF=0.02, QFF=0.04, DFF=0.03, UMF=0.5, UOF=0.06))
    today = pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None).normalize()
    quotes.path_of(quotes.INDEX).parent.mkdir(parents=True)
    past = {quotes.INDEX: "TX ", "2330.TW": "CDF QFF ", "3661.TW": "UOF ", "2454.TW": "DVF "}
    for name, codes in past.items():
        pd.DataFrame(dict(move=0.0, futures=codes), pd.DatetimeIndex([today])).to_parquet(quotes.path_of(name))
    long_ago = pd.DatetimeIndex([today - pd.Timedelta(days=90)])
    pd.DataFrame(dict(move=0.0, futures="DFF "), long_ago).to_parquet(quotes.path_of("1101.TW"))
    pd.DataFrame(dict(before=0.0, futures=None), pd.DatetimeIndex([today])).to_parquet(quotes.path_of("2412.TW"))  # 沒有期貨
    assert quotes.futures_now(today) == {quotes.INDEX: 0.01, "2330.TW": 0.03, "3661.TW": 0.06}  # 標準與小型都活絡就取平均
    assert quotes.futures_now(today + pd.Timedelta(days=1)) == {}
