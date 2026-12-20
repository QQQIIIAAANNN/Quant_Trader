"""合成資料驗證單一技術網路、時點、交易成本與月末執行。"""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from research.joint.inputs import flow_features, institutions, inputs, technical
from research.joint.network import Joint, masks, relative_rank, standardize
from research.joint.monthly import dates_to_trade, rebalance, simulate, cost


def bars(seed=2):
    gen = np.random.default_rng(seed)
    p = 100 * np.exp(gen.normal(.001, .012, 330).cumsum())
    return pd.DataFrame(dict(open=p, close=p, high=p*1.01, low=p*.99, volume=1000, segment=0),
                        index=pd.bdate_range("2013-01-01", periods=len(p)))


def test_indicators_are_causal_and_direction_is_separate_from_strength():
    up = bars()
    up["close"] = np.arange(len(up)) + 100.
    up["high"], up["low"] = up.close + 1, up.close - 1
    rise, fall = technical(up).iloc[-1], technical(up.iloc[::-1]).iloc[-1]
    assert rise.rsi == 100 and rise.di > 0 and rise.adx > 90
    assert fall.rsi == 0 and fall.di < 0 and fall.adx > 90
    assert rise.bias20 > 0 and fall.slope60 < 0
    f = inputs(bars(), bars(3), None, "TW", False)
    cropped = inputs(bars().iloc[:230], bars(3).iloc[:230], None, "TW", False)
    pd.testing.assert_frame_equal(f.loc[cropped.index], cropped)


def test_flow_lag_classification_and_missing_sessions():
    dates = pd.bdate_range("2025-01-01", periods=6)
    data = pd.DataFrame(dict(date=dates[[0, 1, 1, 3]], name=["Dealer", "Dealer_self", "Dealer_Hedging", "Dealer_self"],
                             buy=[3, 2, 4, 1], sell=[1, 4, 2, 3]))
    result = flow_features(data, dates)
    assert result.dealer_1.iloc[1] == .5 and result.dealer_1.iloc[2] == 0
    assert result.dealer_1.iloc[[0, 3, 4, 5]].isna().all()
    assert result.trust_1.isna().all()
    with pytest.raises(ValueError):
        institutions(pd.concat([data, data]))


def test_credit_balance_is_not_retail_and_never_filled_from_future():
    dates = pd.bdate_range("2024-01-01", periods=6)
    data = pd.DataFrame(dict(date=dates, MarginPurchaseBuy=4, MarginPurchaseSell=1,
                             ShortSaleSell=0, ShortSaleBuy=1))
    data.loc[5, "MarginPurchaseBuy"] = 99
    frame = flow_features(data, dates, True)
    assert frame.margin_5.iloc[-1] == .6 and frame.short_5.iloc[-1] == -1
    assert frame.iloc[0].isna().all()


def test_one_shared_head_and_missing_inputs_remain_neutral():
    columns = ["own_d1", "tech_idx_rsi_change", "tech_own_slope5", "total_trust_1", "local_margin_5"]
    modes = masks(columns)
    assert modes["technical"].tolist() == [True, True, True, False, False]
    assert modes["no_rsi"].tolist() == [True, False, True, True, True]
    params = dict(columns=columns, center=torch.ones(5), scale=torch.ones(5), seen=torch.ones(5, dtype=torch.bool))
    x = standardize(pd.DataFrame(dict(own_d1=[2., 3.])), params)
    assert x[:, 1:].eq(0).all()
    net = Joint(torch.ones(10), 24, 5).eval()
    a, b = torch.randn(2, 24), torch.randn(2, 24)
    y = net(a, b, torch.tensor([True, False]), x)
    assert y.shape == (2, 4)
    y.sum().backward()
    assert net.kronos.head.weight.grad.abs().sum() > 0


def test_rank_excludes_index_and_keeps_market_and_dates_separate():
    f = pd.DataFrame(dict(date=[1]*5+[2], market=["TW"]*3+["US"]*3,
                          is_index=[1, 0, 0, 0, 0, 0], relative_target=[1., -.1, .1, .4, .3, .9]))
    assert relative_rank(f)[1:5].tolist() == [.25, .75, .75, .25]
    assert relative_rank(f)[[0, 5]].isnan().all()


def test_first_session_after_month_end_and_no_round_trip_cost():
    cal = pd.to_datetime(["2026-01-29", "2026-01-30", "2026-02-02", "2026-02-03"])
    assert dates_to_trade(cal) == [(cal[1], cal[2])]
    holds = np.array([1., 1.])
    cash, nav, fee, traded = rebalance("US", 0., holds, np.array([100., 100.]), np.zeros(2), [0, 1])
    assert nav == 200 and fee == 0 and cash == 0 and not traded.any()


def test_no_selling_halt_or_spending_unavailable_cash():
    holdings = np.array([10., 0., 0.])
    cash, nav, fees, trades = rebalance("TW", 50000., holdings, np.array([np.nan, 100., 50.]),
                                        np.array([100., 100., 50.]), [1, 2])
    assert holdings[0] == 10 and holdings[2] == 0
    assert cash >= 0 and fees == cost("TW", trades[1])
    assert cash + fees + trades[1] == pytest.approx(nav-1000)


def test_incomplete_month_and_missing_signal_carry_previous_positions():
    dates = pd.bdate_range("2024-01-15", "2024-03-18")
    prices = pd.DataFrame(100., index=dates, columns=list("ABCDEFGH"))
    signal = pd.Timestamp("2024-01-31")
    scores = {signal: pd.DataFrame(dict(symbol=list(prices), rank_full=range(8)))}
    _, monthly, orders, wealth = simulate("US", "rank_full", prices, prices, scores, dates[0], dates[-1])
    assert monthly.complete.tolist() == [True, False]
    assert monthly.skipped.tolist() == [False, True]
    assert orders.date.min() > signal and len(orders) == 8
    assert wealth.iloc[-1] == pytest.approx(wealth.loc["2024-02-02"])
    assert (1 + monthly.net).prod() == pytest.approx(wealth.iloc[-1]/wealth.iloc[0])


def test_stability_excludes_the_unfinished_period():
    from research.joint.evaluate import stability

    rows = []
    for i, day in enumerate(pd.date_range("2025-01-01", periods=13, freq="MS")):
        for name, value in [("rank_full", .01 if i < 12 else -.99), ("equal", 0)]:
            rows.append(dict(market="TW", phase="validation", method=name, complete=i < 12, entry=day, net=value))
    check = stability(pd.DataFrame(rows)).set_index("comparison").loc["equal"]
    assert check.windows == 1 and check.win12 == 1 and check.months == 12
    assert check.trim_full == pytest.approx(1.01**10 - 1)
