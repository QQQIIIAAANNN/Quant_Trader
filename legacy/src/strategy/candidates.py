"""架構第 4 節的每日候選，無訊號日也保留空表。"""

import pandas as pd
import pyarrow.parquet as pq

from quant_trader.backtest.sleeve import COLUMNS
from quant_trader.config import resolve_path


def publish(frame, market, sleeve, days, root=None):
    directory = (root or resolve_path("data/candidates")) / sleeve
    directory.mkdir(parents=True, exist_ok=True)
    if not frame.empty and not (frame.market.eq(market) & frame.sleeve.eq(sleeve)).all():
        raise ValueError("候選市場或策略不同")
    grouped = {pd.Timestamp(d): g for d, g in frame.groupby("date")}
    for d in days:
        path = directory / f"{market}_{d.date()}.parquet"
        temp = path.with_suffix(".tmp")
        grouped.get(d, frame.iloc[:0])[COLUMNS].to_parquet(temp, index=False)
        temp.replace(path)


def read_events(market, sleeve, start, end, root=None):
    directory = (root or resolve_path("data/candidates")) / sleeve
    groups = []
    for path in sorted(directory.glob(f"{market}_*.parquet")):
        day = pd.Timestamp(path.stem.split("_")[1])
        if pd.Timestamp(start) <= day <= pd.Timestamp(end):
            if pq.read_metadata(path).num_rows == 0:
                continue
            data = pd.read_parquet(path, columns=COLUMNS)
            if not (
                data.market.eq(market) & data.sleeve.eq(sleeve) & pd.to_datetime(data.date).eq(day)
            ).all():
                raise ValueError(f"候選檔名與內容不符 {path.name}")
            if not data.empty:
                groups.append(data)
    return pd.concat(groups, ignore_index=True) if groups else pd.DataFrame(columns=COLUMNS)
