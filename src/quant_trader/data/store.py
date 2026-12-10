"""以 parquet 快取資料，已存在就不重抓。"""

import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd


def cached(name: str, fetch: Callable[[], pd.DataFrame], cache_dir: Path | None) -> pd.DataFrame:
    """讀取 cache_dir/name.parquet；不存在時呼叫 fetch() 取得並寫入。cache_dir 為 None 時不快取。"""
    if cache_dir is None:
        return fetch()
    path = Path(cache_dir) / f"{_safe_name(name)}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    frame = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)
    return frame


def _safe_name(name: str) -> str:
    return re.sub(r"[^\w.-]", "_", name)
