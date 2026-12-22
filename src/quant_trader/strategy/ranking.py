"""月選股：每月最後一個交易日依指標排名，取前 N 檔等權持有到下個月底。

指標數值越高越看好；多個指標取橫斷面排名平均。基本面依實際可得時間對齊收盤，
收盤後才公布的資料次一交易日才生效。研究與選拔見 docs/indicators.md。
"""

import numpy as np
import pandas as pd

from quant_trader.data import fundamentals

ZONES = {"TW": "Asia/Taipei", "US": "America/New_York"}
CLOSE = {"TW": pd.Timedelta(hours=13, minutes=30), "US": pd.Timedelta(hours=16)}
POOL = {"TW": 200, "US": 100}  # 每月依 60 日成交值中位數取前幾檔
HISTORY = 252  # 至少一年行情才列入


# ---------- 價格指標 ----------


def momentum_12_1(close):
    """過去 12 個月報酬，扣掉最近 1 個月。"""
    return close.shift(21) / close.shift(252) - 1


def momentum_6(close):
    return close / close.shift(126) - 1


def industry_momentum(momentum, mask, groups):
    """同產業合格股票的平均 6 個月報酬；當期少於 3 檔的產業不計。分類用目前產業別。"""
    groups = groups.reindex(momentum.columns).dropna()
    values = momentum.where(mask)
    output = pd.DataFrame(np.nan, index=momentum.index, columns=momentum.columns)
    for members in groups.groupby(groups).groups.values():
        block = values[list(members)]
        mean = block.mean(axis=1).where(block.notna().sum(axis=1) >= 3)
        output[list(members)] = np.repeat(mean.to_numpy()[:, None], len(members), axis=1)
    return output


# ---------- 基本面指標 ----------


def effective(stamps, market, calendar):
    """在收盤前可得者當日生效，收盤後才可得者次一交易日生效。"""
    local = pd.DatetimeIndex(stamps).tz_convert(ZONES[market]).tz_localize(None)
    days = (local - CLOSE[market]).ceil("D")
    position = calendar.searchsorted(days, side="left")
    return [calendar[i] if i < len(calendar) else None for i in position]


def pit_frame(market, symbols, calendar, measure, as_of):
    """逐檔計算基本面指標，對齊到生效交易日後向前填補。"""
    columns = {}
    for s in symbols:
        history = fundamentals.load(market, [s], as_of)
        if history.empty:
            continue
        values = measure(history)
        if values is None or values.dropna().empty:
            continue
        values = values.dropna()
        days = effective(values.index, market, calendar)
        series = pd.Series(values.to_numpy(), index=days).loc[lambda x: x.index.notna()]
        columns[s] = series.groupby(level=0).last()
    return pd.DataFrame(columns, columns=list(columns) or None).reindex(calendar).ffill()


def first_known(history, kind):
    rows = history[history.kind == kind].sort_values("available_at")
    return rows.drop_duplicates("period", keep="first").set_index("period").sort_index()


def monthly_revenue(history):
    """回傳 (月營收序列，以月份為索引；各月可取得時間)。"""
    rows = first_known(history, "MonthRevenue")
    if rows.empty:
        return None, None
    months = rows.index.to_period("M")
    return pd.Series(rows.revenue.astype(float).to_numpy(), index=months), rows.available_at


def revenue_yoy(history, window=1):
    """近 window 個月營收合計的年增率。"""
    revenue, known = monthly_revenue(history)
    if revenue is None:
        return None
    total = revenue.rolling(window).sum()
    yoy = total / total.reindex(revenue.index - 12).to_numpy() - 1
    return pd.Series(yoy.to_numpy(), index=known)


def revenue_high(history):
    """當月營收相對前 12 個月最高值；大於 1 即創一年新高。"""
    revenue, known = monthly_revenue(history)
    if revenue is None:
        return None
    return pd.Series((revenue / revenue.shift(1).rolling(12).max()).to_numpy(), index=known)


def sue(history, column):
    """標準化盈餘驚喜：單季 EPS 年增額 ÷ 過去 8 季年增額的標準差。"""
    rows = first_known(history, "SEC" if column == "eps_diluted" else "FinancialStatements")
    if rows.empty or column not in rows:
        return None
    rows = rows[rows[column].notna()]
    rows = rows[~rows.index.to_period("Q").duplicated(keep="first")]
    quarters = rows.index.to_period("Q")
    eps = pd.Series(rows[column].astype(float).to_numpy(), index=quarters)
    diff = eps - eps.reindex(quarters - 4).to_numpy()
    scale = diff.shift(1).rolling(8, min_periods=4).std()
    return pd.Series((diff / scale).to_numpy(), index=rows.available_at)


def valuation(field, invert):
    def measure(history):
        rows = history[history.kind == "PER"].sort_values("available_at")
        if rows.empty or field not in rows:
            return None
        value = rows[field].astype(float)
        if invert:
            value = (1 / value).where(value > 0, 0.0)
        return pd.Series(value.to_numpy(), index=rows.available_at)

    return measure


FUNDAMENTAL = {
    "revenue_yoy": ("MonthRevenue", revenue_yoy),
    "revenue_yoy_3m": ("MonthRevenue", lambda h: revenue_yoy(h, 3)),
    "revenue_high": ("MonthRevenue", revenue_high),
    "sue": ("FinancialStatements", lambda h: sue(h, "EPS")),
    "sue_us": ("SEC", lambda h: sue(h, "eps_diluted")),
    "earnings_yield": ("PER", valuation("PER", True)),
}


# ---------- 選股 ----------


def eligible(close, volume, top):
    """有一年行情、且 60 日成交值中位數排在前 top 名。"""
    history = close.notna().rolling(HISTORY).sum() >= HISTORY
    value = (close * volume).rolling(60).median().where(history)
    return history & (value.rank(axis=1, ascending=False) <= top) & close.notna()


def ranks(score, mask):
    return score.where(mask).rank(axis=1, pct=True)


def combine(frames, mask):
    """多個指標的橫斷面排名平均；缺資料的指標不計（例如美股 2011 年前沒有 SEC 財報）。"""
    ranked = [ranks(f, mask) for f in frames]
    total = sum(r.fillna(0) for r in ranked)
    count = sum(r.notna().astype(int) for r in ranked)
    return (total / count).where(count > 0)


def pick(score, mask, day, n):
    row = score.loc[day].where(mask.loc[day]).dropna()
    return sorted(row.nlargest(n).index)


def score(names, market, close, volume, mask, as_of, industries=None):
    """names 例：["mom_12_1", "revenue_high"]。基本面讀取 as_of 以前已知的資料。"""
    calendar, symbols = close.index, list(close.columns)
    frames = []
    for name in names:
        if name == "mom_12_1":
            frames.append(momentum_12_1(close))
        elif name == "industry_mom":
            frames.append(industry_momentum(momentum_6(close), mask, industries))
        else:
            _, measure = FUNDAMENTAL["sue_us" if name == "sue" and market == "US" else name]
            frames.append(pit_frame(market, symbols, calendar, measure, as_of).reindex(columns=symbols))
    return combine(frames, mask)
