"""以申報時可得的財務數字檢驗動能候選的下檔風險。"""
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from research.broad.snapshot import US
from research.trend.evaluate import OUT
from research.trend.filings import parse_reports
from research.trend.fundamentals import ROOT, asof_signal
from research.trend.panel import END, Market, PARAMS, SETTINGS, observations, prices

SPEC = PARAMS["fusion"]
QUALITY = PARAMS["quality"]
FACTORS = ["growth", "cash", "leverage", "valuation"]


def us_reports(symbol):
    """同份原始 10-K 的全年流量與期末存量，避免採用後期重列的比較欄。"""
    raw = json.loads((ROOT / f"{symbol}_sec.json").read_bytes())["facts"]["us-gaap"]
    annual = pd.read_parquet(ROOT / f"{symbol}_sec.parquet")
    filings = {r["accn"] for tag in ("NetIncomeLoss", "ProfitLoss")
               for r in raw.get(tag, {}).get("units", {}).get("USD", []) if r["form"] == "10-K"}
    annual = annual[annual.net_income_year.notna() & annual.accn.isin(filings)].copy()
    for tag, unit, key in [("EarningsPerShareDiluted", "USD/shares", "eps"),
                            ("NetCashProvidedByUsedInOperatingActivities", "USD", "ocf")]:
        facts = {}
        for row in raw.get(tag, {}).get("units", {}).get(unit, []):
            if row["form"] != "10-K" or row["filed"] > END:
                continue
            if 345 <= (pd.Timestamp(row["end"]) - pd.Timestamp(row["start"])).days <= 380:
                facts[(row["accn"], row["end"])] = row["val"]
        annual[key] = [facts.get(pair, np.nan) for pair in zip(annual.accn, annual.end)]
    annual["end"] = pd.to_datetime(annual.end)
    annual["available"] = pd.to_datetime(annual.filed)
    annual = annual.sort_values("available").drop_duplicates("end").sort_values("end")
    previous = annual.revenue_year.shift().where(annual.end.diff().dt.days.between(345, 380))
    annual["available"] = annual.available.cummax()
    annual["growth"] = annual.revenue_year / previous.where(previous > 0) - 1
    annual["income"] = annual.net_income_year
    return annual


def tw_reports(symbol):
    code = symbol.split(".")[0]
    dates = [r for path in ROOT.glob(f"{code}_*_filings.html")
             for r in parse_reports(path.read_text(encoding="utf-8"), code)]
    if not dates:
        return pd.DataFrame()

    def table(name):
        df = pd.read_parquet(ROOT / f"{symbol}_TaiwanStock{name}.parquet")
        df["date"] = pd.to_datetime(df.date)
        return df.pivot_table(index="date", columns="type", values="value", aggfunc="last")

    income = table("FinancialStatements")
    cash, balance = table("CashFlowsStatement"), table("BalanceSheet")
    reports = pd.DataFrame(dates).sort_values("available").drop_duplicates("end", keep="last").set_index("end")
    reports = reports[reports.original].sort_index()
    reports["liability_ratio"] = balance.Liabilities / balance.TotalAssets.where(balance.TotalAssets > 0)
    reports["ocf"] = cash.CashFlowsFromOperatingActivities
    reports["revenue"] = income.Revenue
    reports["profit"] = income.IncomeAfterTaxes
    return tw_ratios(reports)


def tw_ratios(frame):
    """台股現金流量為年初至今，損益表為單季。少一季就不計該期轉換率。"""
    t = frame.sort_index().copy()
    year = t.index.year
    complete = (t.profit.groupby(year).cumcount() + 1 == t.index.quarter)
    t["income"] = t.profit.groupby(year).cumsum(skipna=False).where(complete)
    prior = t.revenue.reindex(t.index - pd.DateOffset(years=1)).to_numpy()
    t["growth"] = t.revenue / np.where(prior > 0, prior, np.nan) - 1
    t["available"] = t.available.cummax()
    return t.rename_axis("end").reset_index()


def eps_adjusted(reports, splits):
    """把申報時 EPS 換成與批次收盤價相同的拆股基準。"""
    eps = reports.eps.copy()
    for row in splits.itertuples():
        a, b = map(float, row.split_factor.split(":"))
        if not a > 0 or not b > 0:
            raise ValueError("拆股倍率無效")
        eps.loc[reports.available < pd.Timestamp(row.report_date)] *= b/a
    return eps


def valuation(pe):
    valid = pe.where(pe > 0)
    prior = valid.shift().rolling(QUALITY["pe_history"], min_periods=QUALITY["pe_min"])
    cutoff = prior.quantile(QUALITY["pe_quantile"])
    return ((pe > 0) & (pe <= cutoff)).where(pe.notna() & cutoff.notna()).astype(float)


@lru_cache(maxsize=32)
def financials(symbol):
    tw = symbol.endswith((".TW", ".TWO"))
    age = QUALITY["filing_max_age"] if tw else SPEC["max_annual_age"]
    reports = tw_reports(symbol) if tw else us_reports(symbol)
    dates = prices(symbol).index
    if reports.empty:
        return pd.DataFrame(index=dates, columns=FACTORS, dtype=float)
    if tw:
        source = pd.read_parquet(ROOT / f"{symbol}_TaiwanStockPER.parquet")
        source["available"] = pd.to_datetime(source.date)
        source = source.sort_values("available")
        source["valuation"] = valuation(source.PER)
        value = asof_signal(dates, source[["available", "valuation"]], QUALITY["pe_max_age"]).valuation
    else:
        splits = pd.read_parquet(US / "stock_split_events.parquet", filters=[("symbol", "=", symbol)])
        reports["eps_adj"] = eps_adjusted(reports, splits)
        quotes = pd.read_parquet(US / "stock_prices.parquet",
                                 filters=[("symbol", "=", symbol), ("report_date", "<=", END)],
                                 columns=["report_date", "close"])
        close = pd.Series(quotes.close.to_numpy(float), index=pd.to_datetime(quotes.report_date)).reindex(dates)
        eps = asof_signal(dates, reports, age).eps_adj
        pe = (close / eps.where(eps > 0)).where(~eps.le(0), 0.)
        value = valuation(pe)
    aligned = asof_signal(dates, reports, age)
    quality = (aligned.income > 0) & (aligned.ocf >= SPEC["min_cash_conversion"] * aligned.income)
    return pd.DataFrame(dict(
        growth=(aligned.growth > SPEC["min_growth"]).where(aligned.growth.notna()).astype(float),
        cash=quality.where(aligned.income.notna() & aligned.ocf.notna()).astype(float),
        leverage=aligned.liability_ratio.between(0, QUALITY["max_liabilities"]).where(
            aligned.liability_ratio.notna()).astype(float),
        valuation=value, available=aligned.available, period_end=aligned.end,
    ), index=dates)


def candidates(market, horizon):
    samples, _ = observations(market, *SETTINGS["backtest"]["out_of_sample"], horizon=horizon)
    calendar = prices("_TWII" if market == Market.TW else "SPY").index
    result = []
    for symbol, group in samples[samples.trend].groupby("symbol"):
        signals = financials(symbol)
        bars = prices(symbol).reindex(calendar)
        for row in group.itertuples(index=False):
            window = bars.loc[row.entry:row.end]
            if not window.volume.gt(0).all() or not window.close.gt(0).all():
                continue
            worst = window.close.min()/window.open.iloc[0]-1
            result.append(dict(**row._asdict(), **signals.loc[row.date].to_dict(), horizon=horizon,
                               worst=worst, severe=worst <= SPEC["tail_loss"]))
    return pd.DataFrame(result)


def compare(data):
    """同一批有四項資料的候選、同一組訊號日，逐因子和全通過各比一次。"""
    known = data.dropna(subset=FACTORS)
    rows = []
    for key in FACTORS + ["combined"]:
        passed = known[FACTORS].eq(1).all(axis=1) if key == "combined" else known[key].eq(1)
        keep = known.loc[passed]
        reject = known.loc[~passed]
        paired = keep.date.unique()
        base = known[known.date.isin(paired)]
        result = dict(filter=key, candidates=len(data), complete=len(known), kept=len(keep), paired_days=len(paired),
                      rejected=len(reject), rejected_severe=reject.severe.sum(), total_severe=known.severe.sum())
        for k in ["net", "severe", "worst"]:
            result["base_" + k] = base.groupby("date")[k].mean().mean()
            result["kept_" + k] = keep.groupby("date")[k].mean().mean()
        rows.append(result)
    return pd.DataFrame(rows)


def main():
    folder = OUT / "fusion"
    folder.mkdir(parents=True, exist_ok=True)
    reports = []
    for market in Market:
        for h in [PARAMS["horizon"], *QUALITY["horizons"]]:
            frame = candidates(market, h)
            frame.to_csv(folder / f"{market.value}_{h}.csv", index=False)
            reports.append(compare(frame).assign(market=market.value, horizon=h))
    result = pd.concat(reports)
    result.to_csv(folder / "summary.csv", index=False)
    print(result[result["filter"] == "combined"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
