import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from quant_trader.data import minutes


def serve(monkeypatch, path):
    monkeypatch.setattr(minutes, "HfFileSystem", lambda: type("Local", (), {"open": lambda self, name: path.open("rb")})())


@pytest.fixture
def remote(tmp_path, monkeypatch):
    """假的遠端檔案：依代號排序，每個區塊三列，BF.B 橫跨兩個區塊。"""
    path = tmp_path / "bars.parquet"
    tickers = ["AA"] * 2 + ["BF.B"] * 3 + ["CAT"] * 4
    stamps = pd.date_range("2024-01-04 14:30", periods=len(tickers), freq="min", tz="UTC")
    table = pa.table(dict(timestamp=stamps, close=[float(i) for i in range(len(tickers))], ticker=tickers))
    pq.write_table(table, path, row_group_size=3)
    serve(monkeypatch, path)
    minutes.layout.cache_clear()
    yield
    minutes.layout.cache_clear()


def test_only_the_requested_ticker_is_returned(remote):
    bars = minutes.minute_bars("BF-B")
    assert bars.Close.tolist() == [2.0, 3.0, 4.0]
    assert bars.index[0] == pd.Timestamp("2024-01-04 14:32", tz="UTC")


def test_unknown_ticker_gives_an_empty_table(remote):
    assert minutes.minute_bars("ABC").empty and minutes.minute_bars("ZZZ").empty


def test_last_taiwan_price_before_the_closing_auction(tmp_path, monkeypatch):
    days = pd.to_datetime(["2024-01-04", "2024-01-05"]).date
    trades = [
        (days[0], "13:20", "2330", 99.0), (days[0], "13:24", "2330", 98.0), (days[0], "13:30", "2330", 100.0),
        (days[0], "13:24", "2317", 0.0), (days[0], "13:30", "2317", 50.0),  # 沒有成交的分鐘是 0
        (days[1], "10:00", "2330", 105.0), (days[1], "13:30", "2330", 100.0), (days[1], "13:30", "2317", 50.0),
    ]  # fmt: skip
    path = tmp_path / "taiwan.parquet"
    pq.write_table(pa.table(dict(zip(("date", "minute", "stock_id", "close"), zip(*trades)))), path, row_group_size=2)
    serve(monkeypatch, path)
    moves = minutes.taiwan_before_close()
    np.testing.assert_allclose(moves["2330"], np.log([0.98, 1.05]))
    assert moves["2317"].isna().all()
