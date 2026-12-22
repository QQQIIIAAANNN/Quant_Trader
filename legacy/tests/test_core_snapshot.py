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

