"""不連網、不載入外部權重的時間邊界與微調測試。"""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from research.indexed.encode import CFG, clean, windows
from research.indexed.adapter import Direction, apply, learn, ridge
from research.indexed.panel import features, labels
from research.indexed.train import select, training_rows


def candles(seed=1):
    rng = np.random.default_rng(seed)
    close = np.exp(rng.normal(.001, .02, 400).cumsum()) * 100
    raw = pd.DataFrame(dict(close=close, open=close, high=close*1.01, low=close*.99,
                            volume=rng.integers(1, 5000, 400)), index=pd.bdate_range("2020-01-01", periods=400))
    return clean(raw, "TW")


def test_quarter_prefix_and_market_features_are_causal():
    bars, index, tech = candles(), candles(2), candles(3)
    earlier = list(windows(bars.iloc[:239]))
    full = list(windows(bars))
    for i, (block, time, dates) in enumerate(earlier):
        np.testing.assert_array_equal(block, full[i][0][:len(block)])
        np.testing.assert_array_equal(time, full[i][1][:len(time)])
        assert len(block) == len(dates) + CFG["warmup"]
    x, z = features(bars, index, tech)
    index.iloc[239:] *= 3
    bars.iloc[239:] *= .6
    tech.iloc[239:] *= 1.2
    x2, z2 = features(bars, index, tech)
    pd.testing.assert_frame_equal(x.iloc[:239], x2.iloc[:239])
    pd.testing.assert_frame_equal(z.iloc[:239], z2.iloc[:239])


def test_missing_date_segment_and_end_of_sample_are_not_losses():
    index = candles()
    bars = index.drop(index.index[20]).copy()
    bars.loc[index.index[40]:, "segment"] = 1
    table = labels(bars, index, 5)
    assert table.up5.iloc[[15, 18, 20, 37, 399]].isna().all()
    assert table.end5.iloc[21] == index.index[26]
    assert table.up5.iloc[21] == (bars.close.loc[index.index[26]] > bars.close.loc[index.index[21]])


def test_purge_rejects_labels_due_on_or_after_fold_start():
    table = pd.DataFrame({"day": [0, 3, 6, 9], "end60": pd.to_datetime(
        ["2025-12-18", "2025-12-19", None, "2025-12-22"])})
    assert training_rows(table, CFG["holdout"]).tolist() == [0]


def test_adaptation_reaches_ffn_and_freeze_is_exact():
    rng = np.random.default_rng(22)
    y = rng.integers(2, size=(300, 3)).astype(float)
    x = rng.normal(size=(300, 23))
    norm = torch.ones(7)
    trained = learn(norm, x, y)
    assert trained.up.weight.abs().sum() > 0
    assert learn(norm, x, y, adapt=False).up.weight.abs().sum() == 0
    clone = Direction(norm, 23)
    clone.load_state_dict(trained.state_dict())
    probe = torch.as_tensor(x[:5])
    torch.testing.assert_close(clone.eval()(probe), trained(probe))
    params = ridge(np.ones((300, 4)), y, 1.)
    np.testing.assert_allclose(apply(params, np.ones((2, 4)))[0], y.mean(0))


def test_selection_weights_folds_equally():
    table = pd.DataFrame({"horizon": [5]*6, "start": [0, 1, 1, 1, 1, 1], "up": [1]*6,
                          "m_0": [0, 1, 1, 1, 1, 1], "m_1": [.5]*6, "m_2": [.2]*6})
    assert select(table, ["m"]) == {"m": {"5": 1}}


def test_market_features_respond_to_fall_and_reject_stale_quotes(monkeypatch, tmp_path):
    from research.indexed import predict
    bars, index = candles(), candles(2)
    index.loc[index.index[-1], "close"] = index.close.iloc[-2] * .94
    _, z = features(bars, index)
    assert z.stress.iloc[-1] == 1 and np.isfinite(z.down_beta.iloc[-1])
    monkeypatch.setattr(predict, "ROOT", tmp_path)
    index.iloc[:-1].to_parquet(tmp_path / "fake.parquet")
    with pytest.raises(ValueError, match="不同步"):
        predict.benchmark("fake", "US", index.index[-1])
    with pytest.raises(ValueError, match="鎖定日"):
        predict.predict("US", bars, bars.index[-1])


def test_extreme_old_volume_is_not_carried_into_later_quarters():
    bars = candles()
    bars.loc[bars.index[:20], "volume"] = 2e14
    full = list(windows(bars))[-1][0]
    short = list(windows(bars.tail(260)))[-1][0]
    np.testing.assert_array_equal(full, short)


def test_volatility_label_is_exactly_next_five_close_returns():
    bars = candles()
    rv = labels(bars, bars, 5).rv5
    assert rv.iloc[0] == pytest.approx(np.log(bars.close.iloc[:6]).diff().std())
    assert rv.tail(5).isna().all()


def test_date_cluster_bootstrap_does_not_treat_copies_as_new_dates():
    from research.indexed.evaluate import interval
    sample = pd.DataFrame(dict(date=pd.bdate_range("2025-01-01", periods=10),
                               up=[1, 0]*5, stock=.51, indexed=.48))
    assert interval(sample, 5) == interval(pd.concat([sample]*4), 5)
