"""讀取 config/ 下的 YAML 設定。

設定檔組合（profile）：
- stocks：settings.yaml + universe.yaml
- broad：沿用 stocks 的技術與風控設定，股票依當期產業分組
- etf：settings.yaml 覆寫 settings_etf.yaml + universe_etf.yaml
"""

from pathlib import Path

import yaml

from quant_trader.models import Market

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_profile(name: str, config_dir: Path = CONFIG_DIR) -> tuple[dict, dict]:
    """回傳 (settings, universe)。"""
    settings = load_yaml(config_dir / "settings.yaml")
    if name == "broad":
        settings = deep_merge(settings, load_yaml(config_dir / "settings_stocks.yaml"))
    override = config_dir / f"settings_{name}.yaml"
    if override.exists():
        settings = deep_merge(settings, load_yaml(override))
    universe_file = "universe.yaml" if name == "stocks" else f"universe_{name}.yaml"
    return settings, load_yaml(config_dir / universe_file)


def resolve_path(relative: str) -> Path:
    return PROJECT_ROOT / relative


def chains_of(ticker: str, universe: dict) -> list[str]:
    """回傳標的所屬的產業鏈 ID（美股龍頭或台股供應商皆可）。"""
    return [
        chain_id
        for chain_id, chain in universe["chains"].items()
        if ticker in chain["leaders"] or ticker in chain["tw_followers"]
    ]


def tradable_tickers(universe: dict) -> list[str]:
    """所有可交易標的，去重並保持設定檔順序。"""
    tickers: dict[str, None] = {}
    for chain in universe["chains"].values():
        for ticker in chain["leaders"] + chain["tw_followers"]:
            tickers[ticker] = None
    return list(tickers)


def market_of(ticker: str) -> Market:
    return Market.TW if ticker.endswith((".TW", ".TWO")) else Market.US


def is_etf(ticker: str) -> bool:
    """台股 ETF 代號以 00 開頭（交易稅 0.1%）。"""
    return market_of(ticker) is Market.TW and ticker.startswith("00")
