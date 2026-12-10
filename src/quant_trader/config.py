"""讀取 config/ 下的 YAML 設定。"""

from pathlib import Path

import yaml

from quant_trader.models import Market

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_settings(path: Path = CONFIG_DIR / "settings.yaml") -> dict:
    return load_yaml(path)


def load_universe(path: Path = CONFIG_DIR / "universe.yaml") -> dict:
    return load_yaml(path)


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
