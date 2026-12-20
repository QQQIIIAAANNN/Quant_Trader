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


def test_cached_matches_reference():
    """選用整合測試，使用本機模型與合成日 K，不下載資料。"""
    import os
    from forecast import load_predictor

    if not all(os.getenv(name) for name in ("KRONOS_WEIGHTS", "KRONOS_DIR")):
        pytest.skip("無 Kronos 研究環境")
    import torch

    predictor = load_predictor("Kronos-base")
    assert not predictor.model.training and not predictor.tokenizer.training
    dates = pd.bdate_range("2025-04-01", periods=69)
    close = 100 + np.sin(np.arange(len(dates)))
    bars = pd.DataFrame(dict(open=close, high=close+1, low=close-1, close=close, volume=1000+close), index=dates)
    paths = []
    for cached in (False, True):
        torch.manual_seed(123)
        rows = forecast_symbol(predictor, bars, 64, 4, dates[63], dates[-1], cached=cached)
        paths.append(rows[0]["paths"])
    np.testing.assert_allclose(*paths, atol=1e-6)


def test_cached_ohlc_reference():
    import os
    if not all(os.getenv(name) for name in ("KRONOS_WEIGHTS", "KRONOS_DIR")):
        pytest.skip("無 Kronos 研究環境")
    import torch
    from cached import sample_bars
    from forecast import load_predictor

    predictor = load_predictor("Kronos-base")
    dates = pd.bdate_range("2025-04-01", periods=69)
    close = 100 + np.sin(np.arange(64))
    bars = pd.DataFrame(dict(open=close-.2, high=close+1, low=close-1, close=close, volume=1000+close),
                        index=dates[:64])
    stamps, future = pd.Series(dates[:64]), pd.Series(dates[64:])
    torch.manual_seed(42)
    expected = predictor.predict_batch([bars]*4, [stamps]*4, [future]*4, pred_len=5,
                                       T=1., top_p=.9, sample_count=1, verbose=False)
    torch.manual_seed(42)
    actual = sample_bars(predictor, bars, stamps, future, 4)
    np.testing.assert_allclose(actual, np.stack([p[["open","high","low","close"]] for p in expected]), atol=1e-5)
