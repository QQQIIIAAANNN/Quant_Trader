import importlib
import pkgutil

import quant_trader
from quant_trader.config import CONFIG_DIR, chains_of, is_etf, load_profile, load_yaml, market_of, tradable_tickers
from quant_trader.models import Market


def test_all_modules_import():
    for module in pkgutil.walk_packages(quant_trader.__path__, "quant_trader."):
        importlib.import_module(module.name)


def test_etf_profile_overrides_only_given_keys():
    base = load_yaml(CONFIG_DIR / "settings.yaml")
    etf, universe = load_profile("etf")
    assert etf["risk"]["max_positions"] == 2
    assert etf["risk"]["trailing_stop_atr_risk_off"] == base["risk"]["trailing_stop_atr_risk_off"]
    override = load_yaml(CONFIG_DIR / "settings_etf.yaml")["technical"]
    inherited = {k: v for k, v in base["technical"].items() if k not in override}
    assert {k: etf["technical"][k] for k in inherited} == inherited
    assert set(tradable_tickers(universe)) == {"SPY", "QQQ", "0050.TW"}


def test_score_weights_sum_to_one():
    weights = load_profile("stocks")[0]["scoring"]["weights"]
    assert abs(sum(weights.values()) - 1.0) < 1e-9


def test_universe_lookup():
    _, universe = load_profile("stocks")
    assert set(chains_of("2317.TW", universe)) == {"ai_server", "apple"}
    tickers = tradable_tickers(universe)
    assert "NVDA" in tickers and len(tickers) == len(set(tickers))


def test_market_and_etf_detection():
    assert market_of("2330.TW") is Market.TW
    assert market_of("NVDA") is Market.US
    assert is_etf("0050.TW") and is_etf("006208.TW")
    assert not is_etf("2330.TW") and not is_etf("SPY")
