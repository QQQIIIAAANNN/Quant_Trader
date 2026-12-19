"""以原始公布日與估值交易日建立可回溯的基本面快照。"""
import json
import math
import time
from pathlib import Path

import pandas as pd
import requests

from quant_trader.config import CONFIG_DIR, load_profile, load_yaml, resolve_path, tradable_tickers
from quant_trader.data.chips import FINMIND_URL, _auth_headers

PARAMS = load_yaml(CONFIG_DIR / "trend.yaml")
SETTINGS, UNIVERSE = load_profile("stocks")
END = str(SETTINGS["backtest"]["out_of_sample"][1])
ROOT = resolve_path("data/trend") / END


def sec_facts(payload):
    """保留每次 10-Q/K 申報的當期數字。舊期比較欄不提前覆寫歷史。"""
    facts = payload["facts"]["us-gaap"]
    rows = []
    tags = ["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
            "Assets", "Liabilities", "StockholdersEquity", "NetIncomeLoss", "ProfitLoss", "Revenues",
            "SalesRevenueNet", "RevenueFromContractWithCustomerExcludingAssessedTax"]
    for tag in tags:
        for row in facts.get(tag, {}).get("units", {}).get("USD", []):
            if row["form"] in ("10-Q", "10-K", "10-Q/A", "10-K/A") and row["filed"] <= END:
                rows.append(dict(tag=tag, **row))
    frame = pd.DataFrame(rows)
    keys = ["filed", "accn", "end"]
    frame = frame[frame.end == frame.groupby("accn").end.transform("max")].copy()
    days = (pd.to_datetime(frame.end) - pd.to_datetime(frame.start)).dt.days
    frame = frame[days.isna() | days.between(75, 105) | days.between(345, 380)].copy()
    frame["period"] = days.reindex(frame.index).gt(300).map({True: "year", False: "quarter"})
    frame.loc[frame.start.isna(), "period"] = "instant"
    table = frame.pivot_table(index=keys, columns=["tag", "period"], values="val", aggfunc="last")

    def value(name, period="instant"):
        return table.get((name, period), pd.Series(index=table.index, dtype=float))

    out = pd.DataFrame(index=table.index)
    out["assets"] = value("Assets")
    equity = value(tags[0]).fillna(value("StockholdersEquity"))
    out["liabilities_estimated"] = value("Liabilities").isna()
    out["liabilities"] = value("Liabilities").fillna(out.assets - equity)
    out["liability_ratio"] = out.liabilities / out.assets.where(out.assets > 0)
    for period in ["quarter", "year"]:
        revenue = value(tags[-1], period).fillna(value("Revenues", period)).fillna(value("SalesRevenueNet", period))
        out["revenue_" + period] = revenue
        out["net_income_" + period] = value("NetIncomeLoss", period).fillna(value("ProfitLoss", period))
    return out.reset_index().dropna(subset=["liability_ratio"]).sort_values(["filed", "end"])


def download(path: Path, url: str, **kwargs):
    if not path.exists():
        time.sleep(.5)
        response = requests.get(url, timeout=60, **kwargs)
        response.raise_for_status()
        payload = response.json()
        if not (payload.get("facts") or payload.get("data")):
            raise ValueError(f"{path.name} 無資料")
        path.write_bytes(response.content)
    return json.loads(path.read_bytes())


def asof_signal(dates, reports, max_age):
    """只使用訊號日前已發布的資料，排除日內公布時間不明與過期資料。"""
    return pd.merge_asof(
        pd.DataFrame({"date": pd.to_datetime(dates).astype(reports.available.dtype)}), reports.sort_values("available"),
        left_on="date", right_on="available", allow_exact_matches=False,
        tolerance=pd.Timedelta(days=max_age),
    ).set_index("date")


def _quality_data(symbol, dates):
    """篩選與儀表板共用同一批估值、申報資料和時間邊界。"""
    cfg = PARAMS["quality"]
    taiwan = symbol.endswith(".TW")
    source = "TaiwanStockPER" if taiwan else "sec"
    frame = pd.read_parquet(ROOT / f"{symbol}_{source}.parquet")
    if frame.empty:
        return pd.DataFrame({"available": pd.NaT, "quality": False}, index=pd.DatetimeIndex(dates, name="date"))
    if taiwan:
        frame = frame.sort_values("date")
        frame["available"] = pd.to_datetime(frame.date)
        pe = frame.PER.where(frame.PER > 0)
        frame["cutoff"] = pe.shift().rolling(cfg["pe_history"], min_periods=cfg["pe_min"]).quantile(cfg["pe_quantile"])
        frame["quality"] = (pe <= frame.cutoff) & (frame.PBR > 0)
        fields = frame[["available", "quality", "PER", "PBR", "cutoff"]]
        age = cfg["pe_max_age"]
    else:
        # 若同日送出多份或後續修訂舊報表，不讓舊財季取代較新的資料。
        periods = pd.to_datetime(frame.end)
        frame = frame[periods == periods.cummax()].copy()
        frame["available"] = pd.to_datetime(frame.filed)
        frame["profit"] = frame.net_income_quarter.fillna(frame.net_income_year)
        frame["quality"] = frame.liability_ratio.between(0, cfg["max_liabilities"]) & (frame.profit > 0)
        fields = frame[["available", "quality", "end", "liability_ratio", "liabilities_estimated",
                        "net_income_quarter", "profit"]]
        age = cfg["filing_max_age"]
    return asof_signal(dates, fields, age)


def quality(symbol, dates):
    return _quality_data(symbol, dates).quality.eq(True)


def _number(value):
    return float(value) if pd.notna(value) and math.isfinite(value) else None


def snapshot(symbol: str, day: pd.Timestamp) -> dict | None:
    """截至研究快照或行情日中較早者。缺漏、過期與不符合條件分開顯示。"""
    as_of = min(pd.Timestamp(END), pd.Timestamp(day.date()))
    try:
        row = _quality_data(symbol, [as_of]).iloc[0]
    except FileNotFoundError:
        return None
    if pd.isna(row.available):
        return None
    if symbol.endswith(".TW"):
        details = dict(pe=_number(row.PER), pbr=_number(row.PBR), cutoff=_number(row.cutoff))
    else:
        details = dict(liability_ratio=_number(row.liability_ratio), estimated=bool(row.liabilities_estimated),
                       net_income=_number(row.profit), period="quarter" if pd.notna(row.net_income_quarter) else "year",
                       end=str(pd.Timestamp(row.end).date()))
    passed = bool(row.quality) if None not in details.values() else None
    return dict(as_of=str(as_of.date()), available=str(row.available.date()), passed=passed, **details)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    for ticker in tradable_tickers(UNIVERSE):
        if ticker.endswith(".TW"):
            for dataset in ["TaiwanStockPER", "TaiwanStockMonthRevenue", "TaiwanStockBalanceSheet"]:
                raw = download(ROOT / f"{ticker}_{dataset}.json", FINMIND_URL, params={
                    "dataset": dataset, "data_id": ticker.split(".")[0],
                    "start_date": SETTINGS["data"]["history_start"], "end_date": END,
                }, headers=_auth_headers())
                frame = pd.DataFrame(raw["data"])
                frame.to_parquet(ROOT / f"{ticker}_{dataset}.parquet", index=False)
                print(ticker, dataset, len(frame), frame.date.min(), frame.date.max(), flush=True)
        else:
            cik = PARAMS["sec_cik"][ticker]
            payload = download(ROOT / f"{ticker}_sec.json",
                               f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
            if int(payload["cik"]) != cik:
                raise ValueError(ticker)
            frame = sec_facts(payload)
            frame.to_parquet(ROOT / f"{ticker}_sec.parquet", index=False)
            print(ticker, len(frame), frame.filed.min(), frame.filed.max(), flush=True)


if __name__ == "__main__":
    main()
