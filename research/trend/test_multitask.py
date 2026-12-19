import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from quant_trader.data.chips import FLOW_COLUMNS
from research.trend.multitask import CHIPS, JointHead, calibrate, factors, metrics, normalize


def test_factors_only_use_past_and_lagged_chips():
    dates = pd.bdate_range("2023-02-01", periods=40)
    close = np.arange(101., 141.)
    bars = pd.DataFrame(dict(open=close-1, close=close, high=close+1, low=close-2, volume=100.), index=dates)
    flows = pd.DataFrame(5., columns=FLOW_COLUMNS, index=dates)
    a = factors(bars, flows)
    assert a.iloc[-1].body == pytest.approx(1/3)
    assert a.iloc[-1].breakout == 0 and a.iloc[-1].streak == 1
    flows.iloc[30] = -30
    bars.iloc[31:] *= 2
    b = factors(bars, flows)
    pd.testing.assert_frame_equal(a.iloc[:31], b.iloc[:31])
    assert b.iloc[31].streak == 0 and b.iloc[31][FLOW_COLUMNS[0]] < 0
    assert factors(bars).has_flows.eq(0).all()
    assert factors(bars)[CHIPS[:-1]].isna().all().all()
    flows.iloc[30] = np.nan
    assert factors(bars, flows).has_flows.iloc[31:36].eq(0).all()


def test_normalization_never_learns_holdout_and_head_updates_both_tasks():
    x = pd.DataFrame(dict(a=[1., 3., 10000.], b=[np.nan, np.nan, 1.]))
    values, stats = normalize(x, [True, True, False], ["a", "b"])
    assert stats["center"] == {"a": 2., "b": 0.}
    assert values[-1].tolist() == [5., 1.] and values[0, 1] == 0
    y, g = torch.ones(3, 4), torch.ones(3, 8)
    head = JointHead(torch.nn.LayerNorm(4), y, g, 2)
    z = head(y, g, torch.from_numpy(values))
    assert z.shape == (3, 2) and not head.norm.weight.requires_grad
    z.sum().backward()
    assert head.adapter[-1].weight.grad is not None
    assert head.side.weight.grad.abs().sum(dim=1).gt(0).all()


def test_calibration_scale_and_direction_baseline():
    df = pd.DataFrame(dict(date=[1, 1, 2, 2], net=[1., -1., 1., -1.],
                           raw_p=[0., 1., 0., 1.], raw_vol=.05, realized=.1))
    cal = calibrate(df)
    assert cal == pytest.approx(dict(weight=0., prior=.5, vol_scale=2.))
    result = metrics(df.assign(p=.5, vol=.1))
    assert result["dates"] == 2 and result["brier"] == .25
    assert result["qlike"] == 0. and result["vol_mae"] == 0.


def test_checkpoint_rejects_incompatible_horizon_before_inference():
    from research.trend.predict_joint import PARAMS, predict

    with pytest.raises(ValueError, match="視窗"):
        predict(None, {"lookback": PARAMS["lookback"], "horizon": PARAMS["horizon"] + 1})
    with pytest.raises(ValueError, match="校準"):
        calibrate(pd.DataFrame())
