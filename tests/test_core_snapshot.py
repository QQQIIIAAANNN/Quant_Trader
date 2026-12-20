import pytest

from quant_trader.config import CONFIG_DIR, load_yaml
from research.core_snapshot import validate


def test_universe_core():
    core = load_yaml(CONFIG_DIR / "universe_core.yaml")
    validate(core)
    assert core["tw_close"] == "2026-12-18"
    assert core["markets"]["TW"]["symbols"][0] == "2330.TW"
    assert any(s.endswith(".TWO") for s in core["markets"]["TW"]["symbols"])
    core["markets"]["TW"]["symbols"][-1] = "2330.TW"
    with pytest.raises(ValueError):
        validate(core)


def test_fred_same_source_fallback_rejects_stale(monkeypatch, tmp_path):
    from datetime import date
    from quant_trader.backtest import core

    def offline(*args, **kwargs):
        raise core.requests.ConnectionError()

    monkeypatch.setattr(core.requests, "get", offline)
    path = tmp_path / "rates.csv"
    path.write_text("observation_date,DGS2\n2026-12-16,4.71\n2026-12-17,4.81\n")
    monkeypatch.setattr(core, "resolve_path", lambda name: path)
    assert len(core.rates(date(2026, 12, 16), date(2026, 12, 20))) == 2
    with pytest.raises(ValueError):
        core.rates(date(2026, 12, 16), date(2026, 12, 24))
