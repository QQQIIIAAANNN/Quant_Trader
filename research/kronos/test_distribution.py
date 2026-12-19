import numpy as np
import pandas as pd
import pytest

import evaluate
from forecast import forecast_symbol


class Predictor:
    def predict_batch(self, frames, stamps, futures, **kwargs):
        assert kwargs["sample_count"] == 1
        assert all(len(frame) == 64 for frame in frames)
        return [pd.DataFrame({"close": [100] * 4 + [price]}) for price in [90, 110]]


def test_distribution_and_horizon(monkeypatch, tmp_path):
    dates = pd.bdate_range("2025-05-01", periods=72)
    bars = pd.DataFrame(100., columns=["open", "high", "low", "close", "volume"], index=dates)
    bars.loc[dates[64]:, "close"] = 110
    rows = forecast_symbol(Predictor(), bars, 64, 2, dates[63], dates[-1])
    assert len(rows) == 1
    assert rows[0]["p_up"] == .5
    assert rows[0]["pred_vol"] == pytest.approx(.1)
    assert rows[0]["q10"] == pytest.approx(-.08)
    assert np.shape(rows[0]["paths"]) == (2, 5)
    monkeypatch.setattr(evaluate, "load_bars", lambda symbol: bars)
    frame = pd.DataFrame(rows).assign(symbol="SPY")
    scored = evaluate.with_outcomes(frame)
    assert scored.realized.iloc[0] == pytest.approx(.1)
    assert evaluate.score(scored, "p_up")["hit"] == 0
    path = tmp_path / "test.parquet"
    frame.to_parquet(path)
    evaluate.main(path)
