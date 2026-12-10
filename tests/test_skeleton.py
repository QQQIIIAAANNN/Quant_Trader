import importlib

from quant_trader.config import chains_of, load_settings, load_universe, market_of, tradable_tickers
from quant_trader.models import Market

MODULES = [
    "quant_trader.cli",
    "quant_trader.data.store",
    "quant_trader.data.market",
    "quant_trader.data.macro",
    "quant_trader.data.chips",
    "quant_trader.data.news",
    "quant_trader.signals.technical",
    "quant_trader.signals.regime",
    "quant_trader.signals.supply_chain",
    "quant_trader.signals.chips",
    "quant_trader.signals.sentiment",
    "quant_trader.strategy.scoring",
    "quant_trader.strategy.sizing",
    "quant_trader.strategy.rules",
    "quant_trader.backtest.costs",
    "quant_trader.backtest.metrics",
    "quant_trader.backtest.engine",
    "quant_trader.execution.broker",
]


def test_all_modules_import():
    for name in MODULES:
        importlib.import_module(name)


def test_score_weights_sum_to_one():
    weights = load_settings()["scoring"]["weights"]
    assert abs(sum(weights.values()) - 1.0) < 1e-9


def test_universe_lookup():
    universe = load_universe()
    assert set(chains_of("2317.TW", universe)) == {"ai_server", "apple"}
    assert "NVDA" in tradable_tickers(universe)
    assert len(tradable_tickers(universe)) == len(set(tradable_tickers(universe)))


def test_market_of():
    assert market_of("2330.TW") is Market.TW
    assert market_of("NVDA") is Market.US
