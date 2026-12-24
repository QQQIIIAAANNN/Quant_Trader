import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from quant_trader.data import minutes


@pytest.fixture
def remote(tmp_path, monkeypatch):
    """假的遠端檔案：依代號排序，每個區塊三列，BF.B 橫跨兩個區塊。"""
    path = tmp_path / "bars.parquet"
    tickers = ["AA"] * 2 + ["BF.B"] * 3 + ["CAT"] * 4
    stamps = pd.date_range("2024-01-04 14:30", periods=len(tickers), freq="min", tz="UTC")
    table = pa.table(dict(timestamp=stamps, close=[float(i) for i in range(len(tickers))], ticker=tickers))
    pq.write_table(table, path, row_group_size=3)
    monkeypatch.setattr(minutes, "HfFileSystem", lambda: type("Local", (), {"open": lambda self, name: path.open("rb")})())
    minutes.layout.cache_clear()
    yield
    minutes.layout.cache_clear()


def test_only_the_requested_ticker_is_returned(remote):
    bars = minutes.minute_bars("BF-B")
    assert bars.Close.tolist() == [2.0, 3.0, 4.0]
    assert bars.index[0] == pd.Timestamp("2024-01-04 14:32", tz="UTC")


def test_unknown_ticker_gives_an_empty_table(remote):
    assert minutes.minute_bars("ABC").empty and minutes.minute_bars("ZZZ").empty
