import pandas as pd

from quant_trader.models import Market
from quant_trader.strategy.momentum import signals, targets


def test_no_short_or_future_data_in_ranking():
    idx = pd.bdate_range("2023-01-01", periods=250)
    c = pd.DataFrame({"up": range(1, 251), "down": range(250, 0, -1)}, index=idx)
    frame = dict(close=c, high=c, low=c, volume=c*0+100, amount=c*0+1e9, segment=c*0)
    score, rules = signals(frame, Market.US)
    assert score.iloc[:240].isna().all().all()
    assert targets(score.iloc[240], *[r.iloc[240] for r in rules["momentum"]], [], 8) == ["up"]
    c.iloc[-1] = 1
    after, _ = signals(frame, Market.US)
    pd.testing.assert_frame_equal(score.iloc[:-1], after.iloc[:-1])
    frame["segment"].iloc[-2, 0] = 1
    assert pd.isna(signals(frame, Market.US)[0].iloc[-2, 0])
