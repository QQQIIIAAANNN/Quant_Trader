import json
import sys

import numpy as np
import pandas as pd
import pytest

from quant_trader.data.sessions import following_days, schedule
from quant_trader.forecast import snapshot


def test_twse_settlement_only_and_us_early_close():
    assert following_days("TW", "2027-02-01", 1).index[0] == pd.Timestamp("2027-02-11")
    assert schedule("US").loc["2026-12-24", "close"] == pd.Timestamp("2026-12-24T18:00Z")
    assert following_days("US", "2026-12-24").index[0] == pd.Timestamp("2026-12-28")


def test_cli_and_file_use_same_values(monkeypatch, tmp_path, capsys):
    pytest.importorskip("torch")
    from quant_trader.forecast import predict

    info = dict(
        symbol="2330.TW",
        day=pd.Timestamp("2026-12-24"),
        close=100,
        vol=0.02,
        waiting=["^N225"],
        quotes={"^TWII": np.log(1.03)},
        opened=False,
    )
    q = np.tile(np.linspace(-1, 1, 9), (len(predict.TARGETS), 1))
    up = np.array([0.6, 0.7, 0.8, 0.4, 0.45, 0.5])
    monkeypatch.setattr(predict, "infer", lambda *args: [(info, q, up)])
    monkeypatch.setattr(snapshot, "revision", lambda _: "v1")
    monkeypatch.setattr(sys, "argv", ["predict", "2330.TW", "--export", str(tmp_path)])
    predict.main()
    doc = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert "100.00" in capsys.readouterr().out and doc["revision"] == "v1"
    assert doc["quotes"]["^TWII"] == pytest.approx(0.03)
    assert doc["targets"][4]["beat"] == 0.45
    assert doc["targets"][5]["p10"] == pytest.approx(100 * np.exp(-0.02 * np.sqrt(20)))
    assert doc["targets"][0]["up"] == 0.6
    with pytest.raises(ValueError, match="權重"):
        predict.snapshots([], "features", "v2")
