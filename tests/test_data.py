import pandas as pd

from quant_trader.data.macro import parse_fred_csv
from quant_trader.data.market import normalize_ohlcv, repair_invalid_prices, repair_split_gaps
from conftest import make_ohlcv
from quant_trader.data.store import cached


def test_cached_fetches_only_once(tmp_path):
    calls = []

    def fetch():
        calls.append(1)
        return pd.DataFrame({"close": [1.0, 2.0]})

    first = cached("ohlcv_^TWII", fetch, tmp_path)
    second = cached("ohlcv_^TWII", fetch, tmp_path)
    assert len(calls) == 1
    pd.testing.assert_frame_equal(first, second)


def test_normalize_ohlcv_drops_timezone_and_renames():
    index = pd.DatetimeIndex(["2024-01-02 00:00", "2024-01-03 00:00"], tz="Asia/Taipei")
    raw = pd.DataFrame(
        {"Open": [1, 2], "High": [1, 2], "Low": [1, 2], "Close": [1, 2], "Volume": [1, 2], "Dividends": [0, 0]},
        index=index,
    )
    frame = normalize_ohlcv(raw)
    assert list(frame.columns) == ["open", "high", "low", "close", "volume"]
    assert frame.index.tz is None and frame.index[0] == pd.Timestamp("2024-01-02")


def test_parse_fred_csv_skips_missing():
    text = "observation_date,DGS2\n2024-01-01,.\n2024-01-02,4.33\n"
    series = parse_fred_csv(text, "DGS2")
    assert series.to_dict() == {pd.Timestamp("2024-01-02"): 4.33}


def test_repair_split_gaps_rescales_history_before_gap():
    bars = make_ohlcv([40.0, 40.4, 10.2, 10.3])
    bars.loc[bars.index[2], "open"] = 10.1
    repaired = repair_split_gaps(bars)
    assert repaired["close"].tolist() == [10.0, 10.1, 10.2, 10.3]
    assert repaired["volume"].iloc[0] == bars["volume"].iloc[0] * 4


def test_repair_split_gaps_keeps_real_crash():
    bars = make_ohlcv([100.0, 55.0, 54.0])  # -45%，非整數倍
    assert repair_split_gaps(bars)["close"].tolist() == [100.0, 55.0, 54.0]


def test_repair_invalid_prices():
    bars = make_ohlcv([10.0, 11.0, 12.0])
    bars.loc[bars.index[1], ["open", "low"]] = 0.0
    bars.loc[bars.index[2], "high"] = 11.5  # 低於收盤
    repaired = repair_invalid_prices(bars)
    assert repaired.loc[bars.index[1], "open"] == 11.0 and repaired.loc[bars.index[1], "low"] == 11.0
    assert repaired.loc[bars.index[2], "high"] == 12.0
