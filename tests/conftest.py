import numpy as np
import pandas as pd
import pytest

from quant_trader.config import load_profile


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
def etf_profile():
    return load_profile("etf")
