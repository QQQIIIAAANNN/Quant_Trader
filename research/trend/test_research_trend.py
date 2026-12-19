
import numpy as np
import pandas as pd
import pytest

from research.trend.evaluate import calibration, portfolio, select
from research.trend.fundamentals import asof_signal, sec_facts
from research.trend.panel import Market, periods, technical, trade


def test_signal_causality_and_low_volume():
    idx = pd.bdate_range("2010-01-01", periods=220)
    close = np.linspace(100, 150, len(idx))
    bars = pd.DataFrame(dict(close=close, high=close + 1, low=close - 1, volume=5_000_000.), index=idx)
    original = technical(bars, Market.TW)
    assert original.trend.iloc[-1]
    bars.iloc[-1, bars.columns.get_loc("volume")] = 100
    changed = technical(bars, Market.TW)
    assert not changed.liquid.iloc[-1]
    pd.testing.assert_frame_equal(original.iloc[:-1], changed.iloc[:-1])
    bars.iloc[-1] = [200., 200., 200., 10_000_000.]
    assert not technical(bars, Market.TW).liquid.iloc[-1]


def test_no_overlapping_returns_or_out_of_period_labels():
    dates = pd.bdate_range("2025-01-02", periods=43)
    parts = periods(dates, dates[0], dates[-1], 20)
    assert len(parts) == 2
    assert parts[0][-1] == parts[1][0]
    assert parts[0][1:].intersection(parts[1][1:]).empty
    assert periods(dates, dates[0], dates[19], 20) == []


def test_point_in_time_data_and_expiry():
    raw = pd.DataFrame({"available": pd.to_datetime(["2024-03-01", "2024-03-06"]), "x": [10, 90]})
    days = pd.to_datetime(["2024-03-01", "2024-03-06", "2024-03-07", "2024-03-20"])
    values = asof_signal(days, raw, 7).x
    assert values.iloc[[0, 3]].isna().all()
    assert values.iloc[1:3].tolist() == [10, 90]


def test_sec_current_filing_and_accounting_identity():
    info = dict(form="10-Q", end="2024-03-31", accn="a", filed="2024-05-01")
    facts = {}
    for tag, val in [("Assets", 200), ("StockholdersEquity", 80), ("ProfitLoss", 9)]:
        record = dict(info, val=val)
        if tag == "ProfitLoss":
            record["start"] = "2024-01-01"
        facts[tag] = {"units": {"USD": [record, dict(record, end="2023-03-31", val=12)]}}
    result = sec_facts({"facts": {"us-gaap": facts}})
    assert len(result) == 1
    assert result.liabilities_estimated.iloc[0]
    assert result.liability_ratio.iloc[0] == pytest.approx(.6)
    assert result.net_income_quarter.iloc[0] == 9


def test_top_three_no_future_ranking_and_real_costs():
    dates = pd.bdate_range("2023-01-01", periods=21)
    frame = pd.DataFrame(dict(date=dates[0], symbol=list("ABCD"), score=[4, 3, 2, 1],
                              net=[-1, 0, .2, 1], benchmark=0.))
    chosen = select(frame)
    assert chosen.symbol.tolist() == ["A", "B", "C"]
    quote = pd.DataFrame(dict(open=100., close=100., volume=1000.), index=dates)
    curve, fills = portfolio(Market.US, [dates], chosen.iloc[:1], {"A": quote}, 30000.)
    qty, paid, proceeds = trade(Market.US, 10000., 100., 100.)
    assert qty == 99 and 0 < proceeds < paid <= 10000
    assert curve.iloc[-1] == pytest.approx(30000 - paid + proceeds)
    assert fills.net.iloc[0] < 0
    idle, empty = portfolio(Market.US, [dates], chosen.iloc[:0], {}, 30000.)
    assert empty.empty and (idle == 30000).all()


def test_high_probability_coverage():
    frame = pd.DataFrame({"market": "TW", "net": [.01, -.01, .02, .01],
                          "Kronos-base_r0": [.7, .9, .4, .6]})
    result = calibration(frame).iloc[0]
    assert result.coverage == .5 and result.precision == .5 and result.hit == .5


def test_low_rank_adapter_updates_only_trainable_weights():
    torch = pytest.importorskip("torch")
    from research.trend.tune import fit
    torch.manual_seed(19)
    norm = torch.nn.LayerNorm(8)
    weights = norm.weight.detach().clone()
    y, g = torch.randn(64, 8), torch.randn(64, 16)
    head = fit(norm, y, g, (y[:, 0] > 0).float(), 4)
    assert torch.equal(weights, norm.weight)
    assert torch.count_nonzero(head.adapter[-1].weight) > 0
    assert torch.isfinite(head(y, g)).all()
