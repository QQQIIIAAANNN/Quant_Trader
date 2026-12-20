import pandas as pd
import pytest

from quant_trader.config import load_profile
from quant_trader.models import Market
from quant_trader.strategy.monthly import signals, targets
from research.swing import Lot, PriceBreak, reconcile, simulate, stop_fill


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


def test_split_adjusts_only_verified_position():
    lot = Lot(1, 1000, 1002, 1400, 0)
    day = pd.Timestamp("2025-03-31")
    with pytest.raises(PriceBreak):
        reconcile(lot, "XYZ", day, 1, 70)
    reconcile(lot, "5314.TWO", day, 1, 70)
    assert lot.shares == 20 and lot.mark == 70 and lot.entry == 50 and lot.paid == 1002


def test_monthly_entry_stop_timing_and_gap_risk():
    dates = pd.to_datetime(["2025-01-31", "2025-02-03", "2025-02-04", "2025-02-05"])
    def column(*values):
        return pd.DataFrame({"A": values}, index=dates)

    frame = dict(open=column(99, 100, 85, 87), close=column(99, 91, 86, 87),
                 low=column(98, 90, 84, 86), segment=column(0, 0, 0, 0))
    scores = column(1, 0, 1, 1)
    rules = scores, {"momentum": (scores > 0, scores > 0)}
    def run(mode):
        return simulate(frame, rules, Market.US, load_profile("stocks")[0], dates[[1, -1]], "momentum", mode)

    _, fills = run("intraday")
    assert fills.price.tolist() == [100, 92]
    assert fills.day.tolist() == [dates[1], dates[1]]
    assert fills.signal.iloc[0] == dates[0]
    assert fills.pnl.iloc[-1] < -8 * fills.shares.iloc[-1]
    assert run("close")[1].price.tolist() == [100, 85]
    assert run("none")[1].price.tolist() == [100]
    assert stop_fill(80, 70, 92) == 80
    assert stop_fill(100, 93, 92) is None
    assert stop_fill(float("nan"), 80, 92) is None
    frame["open"].iloc[1] = float("nan")
    assert run("intraday")[1].empty
