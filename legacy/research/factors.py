"""指標實測：每月底依單一指標選前 N 檔、等權持有到下月底，對照指數 ETF 與同池等權。

有用的指標必須在樣本內與樣本外，年化報酬都同時贏過指數 ETF 與同池等權。
贏過 ETF 但輸給同池等權，代表只是吃到股票池本身的偏差，指標沒有選股能力。

股票池：
- wide（預設）：寬股票池每月依當時 60 日成交值取前段（台股 200、美股 100），含台股下市股。
- core：今日市值前 200／S&P 100 回溯，存活者偏差大，只作對照。
"""

import argparse
from datetime import date

import numpy as np
import pandas as pd

from quant_trader.backtest.periods import END, PERIODS
from quant_trader.config import CONFIG_DIR, load_yaml, resolve_path
from quant_trader.data.market import fetch_many
from quant_trader.strategy.ranking import (
    FUNDAMENTAL,
    POOL,
    combine,
    first_known,
    industry_momentum,
    momentum_6,
    momentum_12_1,
    pit_frame,
    ranks,
    valuation,
)
from quant_trader.strategy.ranking import (
    eligible as wide_eligible,
)
from research import universe_wide

TOP_N = 10
LIQUIDITY = {"TW": 1e8, "US": 2e7}  # core：20 日成交值中位數下限（當地貨幣）
# 與 12-1 月動能合併測試的指標
COMBINED = ["sue", "revenue_yoy", "revenue_yoy_3m", "revenue_high", "earnings_yield", "industry_mom"]
COVERAGE = 0.9  # 基本面指標至少要涵蓋九成曾入選的股票
BENCHMARK = {"TW": "0050.TW", "US": "SPY"}
CALENDAR = {"TW": "^TWII", "US": "SPY"}


# ---------- 行情 ----------


def load_prices(market, universe):
    anchors = fetch_many([BENCHMARK[market], CALENDAR[market]], date(2003, 1, 1), END, resolve_path("data/cache"))
    if universe == "core":
        universe = load_yaml(CONFIG_DIR / "universe_core.yaml")["markets"][market]["symbols"]
        bars = fetch_many(universe, date(2003, 1, 1), END, resolve_path("data/cache"))
    else:
        bars = {s: universe_wide.bars_for(s) for s in universe_wide.symbols(market)}
        bars = {s: b for s, b in bars.items() if len(b)}
        universe = list(bars)
    bars |= anchors
    calendar = bars[CALENDAR[market]].index
    panel = {
        field: pd.DataFrame({s: bars[s][field] for s in universe}).reindex(calendar).ffill(limit=20)
        for field in ("close", "high", "low", "volume")
    }
    panel["benchmark"] = bars[BENCHMARK[market]].close.reindex(calendar).ffill(limit=20)
    return panel


def costs(market):
    c = load_yaml(CONFIG_DIR / "settings.yaml")["costs"][market.lower()]
    fee = c.get("commission", 0) * c.get("discount", 1)
    return fee + c["slippage"], fee + c["slippage"] + c.get("tax_stock", 0)


# ---------- 技術指標（數值越高越看好）----------


def ema(frame, span):
    return frame.ewm(span=span, adjust=False).mean()


def rsi(close, n=14):
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def technical(p):
    close, high, low, volume = p["close"], p["high"], p["low"], p["volume"]
    dif = ema(close, 12) - ema(close, 26)
    mid, sd = close.rolling(20).mean(), close.rolling(20).std()
    low9, high9 = low.rolling(9).min(), high.rolling(9).max()
    return {
        "mom_12_1": momentum_12_1(close),
        "mom_6": momentum_6(close),
        "mom_3": close / close.shift(63) - 1,
        "reversal_1m": -(close / close.shift(21) - 1),
        "high_52w": close / high.rolling(252).max(),
        "ma200_gap": close / close.rolling(200).mean() - 1,
        "macd_dif": dif / close,
        "macd_hist": (dif - ema(dif, 9)) / close,
        "rsi_high": rsi(close),
        "rsi_low": -rsi(close),
        "bollinger_b": (close - (mid - 2 * sd)) / (4 * sd),
        "kd_k": ((close - low9) / (high9 - low9) * 100).ewm(alpha=1 / 3, adjust=False).mean(),
        "low_vol": -close.pct_change().rolling(60).std(),
        "volume_surge": volume.rolling(20).mean() / volume.rolling(120).mean(),
    }


# ---------- 基本面指標（依實際可得時間對齊收盤）----------


def roe(history):
    income = first_known(history, "FinancialStatements")
    equity = first_known(history, "BalanceSheet")
    if income.empty or equity.empty or "IncomeAfterTaxes" not in income or "Equity" not in equity:
        return None
    table = pd.DataFrame(
        dict(
            income=income.IncomeAfterTaxes.astype(float),
            equity=equity.Equity.astype(float),
            known=pd.concat([income.available_at, equity.available_at], axis=1).max(axis=1),
        )
    ).dropna()
    ttm = table.income.rolling(4).sum()
    return pd.Series((ttm / table.equity).where(table.equity > 0).to_numpy(), index=table.known)


def fundamental(market, symbols, calendar):
    as_of = f"{END} 23:59"

    def frame(measure):
        return pit_frame(market, symbols, calendar, measure, as_of)

    if market == "US":
        return {"sue": frame(FUNDAMENTAL["sue_us"][1])}
    tested = ["revenue_yoy", "revenue_yoy_3m", "revenue_high", "sue", "earnings_yield"]
    return {name: frame(FUNDAMENTAL[name][1]) for name in tested} | {
        "book_yield": frame(valuation("PBR", True)),
        "dividend_yield": frame(valuation("dividend_yield", False)),
        "roe": frame(roe),
    }


# ---------- 月調倉回測 ----------


def month_ends(calendar):
    s = pd.Series(calendar, index=calendar)
    return pd.DatetimeIndex(s.groupby(calendar.to_period("M")).last().to_numpy())[:-1]


def eligible(p, market, universe):
    close, volume = p["close"], p["volume"]
    if universe == "wide":
        return wide_eligible(close, volume, POOL[market])
    history = close.notna().rolling(252).sum() >= 252
    liquid = (close * volume).rolling(20).median() >= LIQUIDITY[market]
    return history & liquid & close.notna()


def backtest(picks, close, buy_cost, sell_cost):
    """picks：月底訊號日 → 持股清單；次一交易日收盤成交，期間不再平衡。"""
    calendar = close.index
    equity = pd.Series(np.nan, index=calendar)
    days = list(picks)
    value, old = 1.0, pd.Series(dtype=float)
    for k, signal in enumerate(days):
        start = calendar[calendar.searchsorted(signal, side="right")]
        stop = calendar[calendar.searchsorted(days[k + 1], side="right")] if k + 1 < len(days) else calendar[-1]
        held = picks[signal]
        new = pd.Series(1 / len(held), index=held) if held else pd.Series(dtype=float)
        trade = new.sub(old, fill_value=0)
        value *= 1 - trade.clip(lower=0).sum() * buy_cost - (-trade).clip(lower=0).sum() * sell_cost
        window = close.loc[start:stop]
        if held:
            growth = window[held].ffill() / window[held].iloc[0]
            path = growth.mul(new, axis=1).sum(axis=1)
            last = growth.iloc[-1] * new
            old = last / last.sum()
        else:
            path = pd.Series(1.0, index=window.index)
            old = pd.Series(dtype=float)
        equity.loc[start:stop] = value * path
        value *= path.iloc[-1]
    return equity.dropna()


def top_picks(score, mask, ends, n=-1, gate=None):
    """n=-1 用 TOP_N，n=None 取全部合格股票。"""
    n = TOP_N if n == -1 else n
    output = {}
    for day in ends:
        if gate is not None and not gate.get(day, True):
            output[day] = []
            continue
        row = score.loc[day].where(mask.loc[day]).dropna()
        output[day] = list(row.nlargest(n).index) if n else list(row.index)
    return output


def measure(equity, period, floor):
    start = max(pd.Timestamp(period[0]), floor)
    window = equity.loc[start : period[1]].dropna()
    if len(window) < 20:
        return dict(cagr=np.nan, sharpe=np.nan, max_drawdown=np.nan)
    years = (window.index[-1] - window.index[0]).days / 365.25
    daily = window.pct_change().dropna()
    return dict(
        cagr=(window.iloc[-1] / window.iloc[0]) ** (1 / years) - 1,
        sharpe=daily.mean() / daily.std() * np.sqrt(252),
        max_drawdown=(window / window.cummax() - 1).min(),
    )


# ---------- 預測模型：以所有指標的橫斷面排名預測下月報酬排名 ----------


def forward_ranks(close, ends, mask):
    calendar = close.index
    rows = {}
    for a, b in zip(ends[:-1], ends[1:]):
        start = calendar[calendar.searchsorted(a, side="right")]
        stop = calendar[calendar.searchsorted(b, side="right")]
        rows[a] = (close.loc[stop] / close.loc[start] - 1).where(mask.loc[a]).rank(pct=True)
    return pd.DataFrame(rows).T


def model_scores(features, close, ends, mask, min_months=36):
    from sklearn.ensemble import HistGradientBoostingRegressor

    target = forward_ranks(close, ends, mask)
    stacked = pd.concat(
        {name: ranks(f, mask).loc[ends].stack(future_stack=True) for name, f in features.items()}, axis=1
    )
    stacked["target"] = target.stack(future_stack=True).reindex(stacked.index)
    scores = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    for year in sorted({d.year for d in ends}):
        current = [d for d in ends if d.year == year]
        # 只用標的報酬已在當年第一個訊號日前實現的月份訓練
        past = [d for d in ends[:-1] if ends[ends.get_loc(d) + 1] < current[0]]
        if len(past) < min_months:
            continue
        train = stacked.loc[past].dropna(subset=["target"])
        model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
        model.fit(train.drop(columns="target"), train.target)
        for day in current:
            rows = stacked.loc[[day]].drop(columns="target")
            scores.loc[day, rows.index.get_level_values(1)] = model.predict(rows)
    return scores


# ---------- 主程式 ----------


def prepare(market, universe="wide"):
    """行情、每月合格名單與所有單一指標。"""
    p = load_prices(market, universe)
    calendar = p["close"].index
    mask = eligible(p, market, universe)
    ends = month_ends(calendar)
    keep = mask.loc[ends].any()  # 只保留曾經入選的股票，節省記憶體
    p = {k: (v.loc[:, keep] if k != "benchmark" else v) for k, v in p.items()}
    mask, close = mask.loc[:, keep], p["close"]
    found = fundamental(market, list(close.columns), calendar)
    # 只有部分股票有資料的指標會偏向資料齊全的大型股（存活者偏差），不納入
    covered = {k: v for k, v in found.items() if v.shape[1] >= COVERAGE * close.shape[1]}
    print(market, "資料覆蓋不足，不測：", sorted(set(found) - set(covered)), flush=True)
    singles = technical(p) | covered
    singles["industry_mom"] = industry_momentum(singles["mom_6"], mask, universe_wide.industries(market))
    average = p["benchmark"].rolling(200).mean()
    return dict(
        p=p,
        close=close,
        mask=mask,
        ends=ends,
        costs=costs(market),
        floor=p["benchmark"].first_valid_index(),
        trend=(p["benchmark"] > average) | average.isna(),
        singles=singles,
    )


def evaluate(market, universe="wide"):
    ctx = prepare(market, universe)
    singles, mask, close, ends = ctx["singles"], ctx["mask"], ctx["close"], ctx["ends"]
    buy, sell = ctx["costs"]
    combos = {f"mom_12_1+{x}": ["mom_12_1", x] for x in COMBINED if x in singles}
    scores = dict(singles) | {name: combine([singles[x] for x in parts], mask) for name, parts in combos.items()}
    scores["gbm_model"] = model_scores(singles, close, ends, mask)

    curves = {name: backtest(top_picks(s, mask, ends), close, buy, sell) for name, s in scores.items()}
    curves["ETF"] = ctx["p"]["benchmark"].loc[ctx["floor"]:]
    curves["EW_pool"] = backtest(top_picks(close, mask, ends, n=None), close, buy, sell)
    return curves, scores, ctx


def table(market, curves, floor):
    rows = []
    for name, equity in curves.items():
        row = dict(market=market, indicator=name)
        for label, period in PERIODS.items():
            for k, v in measure(equity, period, floor).items():
                row[f"{label}_{k}"] = v
        rows.append(row)
    frame = pd.DataFrame(rows).set_index("indicator")
    base = frame.loc[["ETF", "EW_pool"]]
    frame["useful"] = [
        all(frame.loc[n, f"{p}_cagr"] > base[f"{p}_cagr"].max() for p in ("IS", "OOS")) for n in frame.index
    ]
    return frame


def main():
    global TOP_N
    parser = argparse.ArgumentParser()
    parser.add_argument("markets", nargs="*", default=["TW", "US"])
    parser.add_argument("--universe", choices=["wide", "core"], default="wide")
    parser.add_argument("--top", type=int, default=TOP_N, help="每月持股檔數")
    args = parser.parse_args()
    TOP_N = args.top
    folder = resolve_path("reports/factors")
    folder.mkdir(parents=True, exist_ok=True)
    for market in args.markets:
        curves, scores, ctx = evaluate(market, args.universe)
        result = table(market, curves, ctx["floor"])
        # 對有用的指標，加測大盤濾網：ETF 收盤低於 200 日均線時月底改持現金
        buy, sell = ctx["costs"]
        for name in result.index[result.useful]:
            picks = top_picks(scores[name], ctx["mask"], ctx["ends"], gate=ctx["trend"])
            curves[f"{name}+trend"] = backtest(picks, ctx["close"], buy, sell)
        result = table(market, curves, ctx["floor"])
        name = f"{market}_{args.universe}" + ("" if args.top == 10 else f"_top{args.top}")
        result.to_csv(folder / f"{name}.csv")
        pd.DataFrame(curves).to_parquet(folder / f"{name}_equity.parquet")
        cols = [f"{p}_{k}" for p in PERIODS for k in ("cagr", "sharpe", "max_drawdown")]
        print(market)
        print(result[cols + ["useful"]].sort_values("OOS_cagr", ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
