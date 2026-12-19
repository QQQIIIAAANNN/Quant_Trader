"""K 線預測、觀察欄與回放的時間邊界。"""
import numpy as np
import pandas as pd
import pytest

from quant_trader.models import Market
from research.kronos import chart
from research.kronos.context import amounts, flow_summary, shares


def example():
    return pd.DataFrame([[10, 15, 9, 14, 200], [12, 13, 7, 8, 50], [8, 10, 6, 7, 100]],
                        index=pd.to_datetime(["2026-01-29", "2026-01-30", "2026-02-02"]),
                        columns=chart.COLUMNS)


@pytest.mark.parametrize("freq", ["W", "M"])
def test_aggregate_open_extremes_close_and_volume(freq):
    a, b = chart.historical(example(), freq)
    assert a == dict(start="2026-01-29", end="2026-01-30", open=10, high=15, low=7, close=8, volume=250)
    assert b["end"] == "2026-02-02" and b["volume"] == 100


def test_paths_aggregate_before_median_and_price_tolerance():
    # 兩條路徑的高點在不同日，先合併路徑會低估週高。
    dates = example().index[:2]
    bars = np.array([[[10, 21, 5, 10], [10, 12, 6, 10.000001]],
                     [[10, 13, 6, 12], [10, 20, 3, 12]]])
    item, = chart.projected(bars, dates, "W", 10.)
    assert item["high"] == 20.5 and item["low"] == 4
    assert item["up"] == 1 and item["p10"] < item["close"] < item["p90"]
    assert item["close"] == chart.projected(bars, dates, "D", 10.)[-1]["close"]


def test_invalid_decoded_wicks_still_contain_body():
    item, = chart.projected(np.array([[[10, 8, 12, 15]]]), example().index[:1], "D", 10.)
    assert item["high"] == 15 and item["low"] == 8
    with pytest.raises(ValueError):
        chart.validate(np.zeros((32, 1, 4)), 1)


def test_exchange_holidays_and_close_buffer():
    pytest.importorskip("exchange_calendars")
    day = pd.Timestamp("2026-12-24")
    for market in Market:
        assert chart.sessions(market, day, 1)[0] == pd.Timestamp("2026-12-28")
    # 紐約耶誕前夕提早收盤，再等半小時。
    assert chart.closed_day(Market.US, pd.Timestamp("2026-12-24T18:20Z")) < day
    assert chart.closed_day(Market.US, pd.Timestamp("2026-12-24T18:31Z")) == day


def test_replay_future_prices_do_not_change_prediction(monkeypatch):
    pytest.importorskip("exchange_calendars")
    dates = chart.calendar(Market.US).sessions_in_range("2024-12-01", "2026-11-19")
    frame = pd.DataFrame(100., index=dates, columns=chart.COLUMNS)
    day = dates[-61]

    def simulate(symbol, history, future):
        assert history.index.max() == day and future[0] > day
        return np.full((32, 60, 4), history.close.mean())

    monkeypatch.setattr(chart, "paths", simulate)
    first = chart.scenario("SPY", frame, day, True)
    frame.loc[dates[-60]:, "close"] *= 1.2
    second = chart.scenario("SPY", frame, day, True)
    assert first.pop("actual") != second.pop("actual")
    assert first == second
    assert first["M"]["history"][-1]["end"] == str(day.date())
    for n in [5, 20, 60]:
        for freq in chart.FREQUENCIES:
            assert first[freq][n][0]["start"] == str(dates[-60].date())
            assert first[freq][n][-1]["end"] == str(dates[n-61].date())


def test_turnover_date_check_sector_weight_and_unmatched():
    data = {"date": "20261218", "tables": [{"fields": ["證券代號", "成交金額"],
            "data": [["2330", "3,000"], ["1234", "1,000"], ["0050", "10,000"]]}]}
    with pytest.raises(ValueError):
        amounts(data, pd.Timestamp("2026-12-17"), "上市")
    prices = amounts(data, pd.Timestamp("2026-12-18"), "上市")
    roster = pd.DataFrame({"Code": ["2330", "1234"], "sector": ["半導體", "食品"], "market": "上市"})
    assert shares(roster, prices)["半導體"] == .75
    with pytest.raises(ValueError):
        shares(roster, prices.iloc[:1])


def test_missing_flows_never_imputed_as_zero():
    flows = pd.DataFrame({"foreign_net": [-1000]*17 + [2000]*3,
                          "trust_net": [-1000]*20, "dealer_net": [0]*20})
    assert flow_summary(flows) == [[2., 4., -11., 3], [-1., -5., -20., -20], [0., 0., 0., 0]]
    flows.loc[0, "foreign_net"] = np.nan
    assert flow_summary(flows) is None


def test_escape_in_offline_html(tmp_path):
    page = chart.render({"name": "</script><img>"}, tmp_path)
    assert "</script><img>" not in page.read_text(encoding="utf-8")


def test_forward_records_keep_first_timestamp_and_exclude_replay(tmp_path):
    point = dict(end="2026-12-28", close=110., p10=95., p90=120., up=24)
    live = dict(day="2026-12-18", last=100., D={n: [point] for n in chart.PERIODS})
    data = dict(generated="initial", samples=32, entries={"SPY": dict(live=live, replay={"last": 999})})
    root = tmp_path / "published"
    chart.save_records(data, root, tmp_path)
    chart.save_records(dict(data, generated="later"), root, tmp_path)
    records = pd.read_csv(root / live["day"] / "SPY.csv")
    assert records.generated.tolist() == ["initial"]*3
    assert set(records["last"]) == {100.}
    assert set(pd.read_csv(tmp_path / "forecast.csv").generated) == {"later"}


def test_direction_is_separate_from_interval_coverage():
    def item(actual):
        point = dict(end="future", p10=102., p90=104., close=103.)
        prior = dict(last=100., actual=actual, D={n: [point] for n in chart.PERIODS})
        return dict(market="TW", replay=prior)

    result = chart.replay_summary({"a": item({"future": 120.}), "b": item({"future": 100.00001}), "c": item({})})
    assert result["TW"][5] == dict(count=2, hits=1, inside=0)


def test_twse_settlement_only_dates_are_not_trading_days():
    pytest.importorskip("exchange_calendars")
    result = chart.sessions(Market.TW, pd.Timestamp("2027-02-01"), 2)
    assert list(result) == list(pd.to_datetime(["2027-02-11", "2027-02-12"]))


def test_calendar_revision_preserves_first_target(tmp_path):
    point = dict(end="2027-03-24", close=110., p10=95., p90=120., up=24)
    live = dict(day="2026-12-18", last=100., D={n: [point.copy()] for n in chart.PERIODS})
    data = dict(generated="initial", samples=32, entries={"2330.TW": dict(live=live)})
    root = tmp_path / "published"
    chart.save_records(data, root, tmp_path)
    live["D"][60][0]["end"] = "2027-03-26"
    for _ in range(2):
        chart.save_records(dict(data, generated="later"), root, tmp_path)
    files = list((root / live["day"]).glob("*.csv"))
    assert len(files) == 2
    assert {pd.read_csv(p).target.iloc[-1] for p in files} == {"2027-03-24", "2027-03-26"}


def test_volatility_reference_uses_trading_days_across_frequencies():
    dates = pd.bdate_range("2025-02-17", periods=20)
    paths = np.full((2, len(dates), 4), 103.)
    for freq in ("D", "W", "M"):
        point = chart.projected(paths, dates, freq, 100., .03)[-1]
        assert point["hv_low"] == pytest.approx(100*np.exp(-chart.Z90*.03*np.sqrt(20)))
        assert point["hv_high"] == pytest.approx(100*np.exp(chart.Z90*.03*np.sqrt(20)))
        assert point["close"] == point["p10"] == point["p90"] == 103.
