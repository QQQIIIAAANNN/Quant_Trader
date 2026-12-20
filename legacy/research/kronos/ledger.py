"""核對已留存的前瞻預測。只讀本機檔案，不為過去的日期補作預測。"""
from functools import lru_cache

import numpy as np
import pandas as pd

from quant_trader.config import market_of
from quant_trader.data.market import clean_ohlcv
from research.kronos.chart import PERIODS, calendar
from research.kronos.forecast import SYMBOLS


def records(root, now):
    """同標的、同起點、同期間只取一筆。次日開盤後的日曆修訂不能回頭改答案。"""
    files = sorted((root / "published").glob("*/*.csv"))
    if not files:
        return pd.DataFrame()
    table = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    if not table.generated.map(lambda stamp: pd.Timestamp(stamp).tzinfo is not None).all():
        raise ValueError("前瞻預測的產生時間須含時區")
    table["generated"] = pd.to_datetime(table.generated, utc=True, format="ISO8601")
    table = table.loc[table.generated <= now].sort_values("generated", kind="stable")
    table[["as_of", "target"]] = table[["as_of", "target"]].apply(pd.to_datetime)
    numbers = table[["last", "p10", "median", "p90", "samples", "up"]]
    if (not np.isfinite(numbers).all().all() or (numbers.drop(columns="up") <= 0).any().any()
            or (table.target <= table.as_of).any() or (table.p10 > table["median"]).any()
            or (table.p90 < table["median"]).any() or not table.up.between(0, table.samples).all()):
        raise ValueError("前瞻預測的日期、路徑數或收盤分位數無效")
    table["market"] = table.symbol.map(lambda s: market_of(s).value)
    rows = []
    for (symbol, day, n), group in table.groupby(["symbol", "as_of", "horizon"]):
        if symbol not in SYMBOLS or n not in PERIODS:
            raise ValueError(f"無法核對 {symbol} {n} 日")
        cal = calendar(market_of(symbol))
        first = cal.session_close(day)
        cutoff = cal.session_open(cal.next_session(day))
        valid = group[(group.generated >= first) & (group.generated < cutoff)]
        if valid.empty:
            row = group.iloc[0]
            status = "excluded"
        else:
            # 同到期日保留最早留存值，不同到期日則用開盤前最後一次修訂。
            row = valid[valid.target == valid.target.iloc[-1]].iloc[0]
            status = "pending"
            # 日後遇到臨時休市，不把預測移至下一個可成交日。
            if not cal.is_session(row.target):
                if now.tz_convert(cal.tz).date() >= row.target.date():
                    status = "missing"
            elif cal.session_close(row.target) + pd.Timedelta(minutes=30) <= now:
                status = "missing"
        rows.append(dict(row, status=status, versions=len(group)))
    return pd.DataFrame(rows)


def settle(root, now):
    """取最早可核對的完整快照。兩端同基準還原以排除配息、分割等造成的假跳空。"""
    table = records(root, now)
    if table.empty:
        return table
    table["actual"] = np.nan
    table["snapshot"] = pd.NaT

    @lru_cache(maxsize=32)
    def prices(path):
        frame = clean_ohlcv(pd.read_parquet(path))
        return frame.close.where(frame.volume > 0)

    for symbol, group in table[table.status == "missing"].groupby("symbol"):
        cal = calendar(market_of(symbol))
        files = sorted(root.glob(f"????-??-??/{symbol}.parquet"))
        for row in group.itertuples():
            if not cal.is_session(row.target):
                continue
            for file in files:
                day = pd.Timestamp(file.parent.name)
                if day < row.target or cal.session_close(day) + pd.Timedelta(minutes=30) > now:
                    continue
                before, after = prices(file).reindex([row.as_of, row.target])
                if 0 < before < np.inf and 0 < after < np.inf:
                    table.loc[row.Index, ["actual", "snapshot", "status"]] = (
                        row.last * after / before, day, "settled"
                    )
                    break
    return table
