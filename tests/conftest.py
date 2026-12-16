import numpy as np
import pandas as pd
import pytest

from quant_trader.backtest.dataset import RawData, build_dataset
from quant_trader.config import CONFIG_DIR, load_profile, load_yaml


def make_ohlcv(closes, start="2020-01-01", volume=1_000_000.0) -> pd.DataFrame:
    """以收盤價序列造日 K：開盤 = 前一日收盤，高低各 ±1%。"""
    close = pd.Series(closes, dtype=float, index=pd.bdate_range(start, periods=len(closes), name="date"))
    open_ = close.shift(1).fillna(close.iloc[0])
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * 1.01,
            "low": np.minimum(open_, close) * 0.99,
            "close": close,
            "volume": volume,
        }
    )


@pytest.fixture
def base_settings() -> dict:
    """預設參數 settings.yaml（不含 profile 覆寫）。"""
    return load_yaml(CONFIG_DIR / "settings.yaml")


@pytest.fixture
def etf_profile():
    return load_profile("etf")


@pytest.fixture
def synthetic_raw(etf_profile) -> RawData:
    """長期上漲（帶週期性回檔與隨機爆量）後崩跌，套用到所有標的。"""
    rng = np.random.default_rng(0)
    n = 500
    trend = np.r_[np.linspace(100, 220, 420), np.linspace(220, 150, 80)]
    closes = trend * (1 + 0.05 * np.sin(np.arange(n) / 6)) * (1 + rng.normal(0, 0.005, n))
    volume = np.where(rng.random(n) < 0.15, 3e6, 1e6)
    tickers = ["SPY", "QQQ", "^TWII", "0050.TW", "006208.TW", "^VIX", "TWD=X"]
    bars = {t: make_ohlcv(closes, volume=volume) for t in tickers}
    days = bars["SPY"].index
    macro = {
        "vix": pd.Series(15.0, index=days),
        "usdtwd": pd.Series(30.0, index=days),
        "us2y": pd.Series(2.0, index=days),
        "fed_funds": pd.Series(2.0, index=days),
    }
    return RawData(bars=bars, macro=macro, flows={}, news_scores=None)


@pytest.fixture
def synthetic_data(etf_profile, synthetic_raw):
    settings, universe = etf_profile
    return build_dataset(synthetic_raw, settings, universe), settings
