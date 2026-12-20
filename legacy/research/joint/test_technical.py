"""純技術輸出的時點、權重、評估與交易隔離。"""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from research.joint.accuracy import daily_ic, direction, interval, paired
from research.joint.network import Joint, REMOVE, predict
from research.joint.technical import H, apply_gates, gates, moments, settled, weighted


def observations():
    days = pd.date_range("2022-12-01", periods=2)
    rows = []
    for i, day in enumerate(days):
        for s in range(10):
            ret = (s-5) / 100
            rows.append(dict(date=day, market="TW", start="2022-01-01", end=day+pd.Timedelta(days=30),
                             symbol=str(s), is_index=int(s == 9), horizon=20, up=float(ret > 0), ret=ret,
                             rank_base=.5, rank_full=.5 + ret * (1-2*i), prior=.6, full=.4, base=.5))
    f = pd.DataFrame(rows)
    for key in REMOVE:
        f["rank_no_"+key] = f.rank_base if key == "ma" else f.rank_full
    return f


def test_label_cutoff_and_no_influence_from_unsettled_observations():
    f = observations()
    past = settled(f, "2022-01-01", "2023-01-01")
    assert len(past) == 10
    expected = gates([moments(past)])
    assert expected["ma"] > 0
    f.loc[f.end >= "2023-01-01", "ret"] = 100
    assert gates([moments(settled(f, "2022-01-01", "2023-01-01"))]) == expected


def test_inactive_groups_stay_neutral_and_weights_never_reverse():
    f = observations()
    assert set(gates([]).values()) == {0.}
    assert set(gates([moments(f.tail(10))]).values()) == {0.}
    out = gates([moments(f.head(10))])
    assert out["ma"] == 1 and sum(out.values()) == 1
    with pytest.raises(ValueError):
        moments(f.head(4))


def test_checkpoint_folding_matches_held_out_formula_and_preserves_direction():
    f = observations()
    columns = ["own_d1", "tech_own_slope5", "tech_own_rsi", "local_dealer_1", "tech_idx_k"]
    n, p = len(f), len(columns)
    params = dict(columns=columns, seen=torch.ones(p, dtype=torch.bool),
                  center=torch.zeros(p), scale=torch.ones(p), prior=torch.full((4, len(H)), .6))
    torch.manual_seed(3)
    net = Joint(torch.ones(4), 12, p).eval()
    torch.nn.init.normal_(net.linear.weight, std=.1)
    f[columns] = torch.randn(n, p).numpy()
    f["pos"] = 0
    args = (net, params, f, np.ones((n, 12)), np.ones((1, 12)))
    pred = predict(*args)
    for k in pred:
        if k.startswith("rank_"):
            f[k] = pred[k]
    w = dict(zip(REMOVE, np.linspace(0, 1, len(REMOVE))))
    expected = weighted(f, w, torch.ones(len(H)))
    apply_gates(net, columns, w)
    after = predict(*args)
    np.testing.assert_allclose(after["full"], pred["full"])
    stocks = f.is_index == 0
    np.testing.assert_allclose(after["rank_full"][stocks], expected.strength[stocks], atol=2e-7)
    assert expected.strength[~stocks].isna().all()


def test_daily_correlations_keep_ties_and_require_matching_baseline():
    f = observations()
    f["strength"] = f.rank_full
    ic = daily_ic(paired(f, f))
    assert ic.n.tolist() == [9, 9]
    np.testing.assert_allclose(ic.strength, [1, -1])
    np.testing.assert_allclose(ic.rank_base, 0)
    with pytest.raises(ValueError):
        paired(f, f.iloc[1:])
    with pytest.raises(ValueError):
        paired(f, pd.concat([f, f]))


def test_block_uncertainty_and_calibrated_probability_scores():
    assert np.isnan(interval([1, 2])).all()
    assert interval(np.ones(301)).tolist() == [1., 1.]
    f = observations()
    f["probability"] = f.prior
    assert all(r["delta"] == 0 for r in direction(f, "test"))


def test_reference_indicators_never_emit_trade_flags(monkeypatch):
    from research.joint import live
    from research.indexed import encode
    from research.kronos import chart

    day = pd.Timestamp("2026-11-30")
    monkeypatch.setattr(encode, "series", lambda *args: None)
    monkeypatch.setattr(chart, "load_quotes", lambda *args: None)
    def mock_forecast(*args, technical):
        assert technical
        return dict(model="test", sources=[], rank=.5, neutral=[60], joint={"20": .56}, benchmark={"20": .53})
    monkeypatch.setattr(live, "forecast", mock_forecast)
    table = live.watchlist("US", day, technical=True)
    assert {"selected", "month_end"}.isdisjoint(table)
    assert table.stock_up20.eq(.56).all() and table.index_up20.eq(.53).all()
    assert table.percentile.nunique() == 1


def test_trailing_regime_does_not_use_future_index(monkeypatch):
    from research.joint import accuracy

    dates = pd.bdate_range("2020-01-01", periods=65)
    prices = pd.DataFrame(dict(close=np.arange(65)+10., segment=0), index=dates)
    monkeypatch.setattr(accuracy, "series", lambda *args: prices)
    ic = pd.DataFrame(dict(date=dates[20:40], market="TW", index_return=-.2))
    original = accuracy.regime(ic)
    assert original.trailing_index.gt(0).all()
    prices.loc[dates[40]:, "close"] = 0.
    ic["index_return"] = .2
    pd.testing.assert_series_equal(original.trailing_index, accuracy.regime(ic).trailing_index)


def test_rank_fit_is_invariant_to_market_specific_offsets():
    f = observations().head(10)
    m = moments(f)
    other = f.assign(market="US", ret=f.ret+100)
    np.testing.assert_allclose(m, moments(pd.concat([f, other], ignore_index=True)), atol=1e-12)
