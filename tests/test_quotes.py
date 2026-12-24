import numpy as np
import pandas as pd

from quant_trader.data import quotes


def futures(day, **values):
    row = dict(date=day, contract_date="202401", open=101.0, close=99.0, spread=-1.0, volume=5000, trading_session="position")
    return row | values


def test_futures_use_the_busiest_day_session_contract():
    days = [f"{d:%Y-%m-%d}" for d in pd.bdate_range("2024-01-01", periods=12)]
    rows = [futures(day) for day in days]
    rows += [futures(day, contract_date="202402", open=500.0, volume=10) for day in days]
    rows += [futures(day, contract_date="202401/202402", open=700.0, volume=9e6) for day in days]
    rows += [futures(day, open=900.0, volume=9e6, trading_session="after_market") for day in days]
    moves = quotes.futures_moves(pd.DataFrame(rows))
    assert len(moves) == 2  # 前 10 天還不知道平常的成交量
    np.testing.assert_allclose(moves, np.log(101 / 100))


def test_quiet_futures_are_ignored():
    days = [f"{d:%Y-%m-%d}" for d in pd.bdate_range("2024-01-01", periods=30)]
    rows = pd.DataFrame([futures(day, volume=quotes.MIN_CONTRACTS - 1) for day in days])
    assert quotes.futures_moves(rows).empty


def test_premarket_move_starts_from_the_previous_close_without_the_dividend():
    prices = {
        "2024-01-04 15:30": 100.0, "2024-01-04 17:00": 130.0,  # 盤後不算收盤
        "2024-01-05 04:00": 90.0, "2024-01-05 08:00": 101.0, "2024-01-05 09:00": 150.0,  # 09:00 以後不採用
        "2024-01-05 09:30": 102.0, "2024-01-05 15:30": 104.0,
        "2024-01-08 07:00": 103.0,  # 今天還沒開盤
    }  # fmt: skip
    index = pd.DatetimeIndex(list(prices), tz="America/New_York")
    hours = pd.DataFrame(dict(Close=list(prices.values()), Dividends=0.0), index=index)
    hours.loc["2024-01-05 04:00", "Dividends"] = 1.0
    moves = quotes.premarket_moves(hours)
    assert moves.index.tolist() == [pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-08")]
    np.testing.assert_allclose(moves, [np.log(101 / 99), np.log(103 / 104)])


def test_update_keeps_quotes_the_source_has_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(quotes, "CACHE", tmp_path)
    monkeypatch.setattr(quotes, "END", pd.Timestamp("2100-01-01").date())  # 永遠當作需要更新
    old, new = (pd.Series(v, index=pd.DatetimeIndex(d)) for v, d in (([0.1, 0.2], ["2024-01-04", "2024-01-05"]), ([0.3], ["2024-01-05"])))
    for moves in (old, new):
        monkeypatch.setattr(quotes, "fetch_quotes", lambda symbol: moves)
        quotes.update_quotes("AAPL")
    assert quotes.quotes_for("AAPL").tolist() == [0.1, 0.3]
    assert quotes.quotes_for("MSFT").empty
