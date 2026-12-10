"""以 parquet 快取資料，已存在就不重抓。"""

from collections.abc import Callable
from pathlib import Path

import pandas as pd


def cached(name: str, fetch: Callable[[], pd.DataFrame], cache_dir: Path) -> pd.DataFrame:
    """讀取 cache_dir/name.parquet；不存在時呼叫 fetch() 取得並寫入。"""
    raise NotImplementedError("T02")
