"""以原始公布日與估值交易日建立可回溯的基本面快照。"""
import json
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


def quality(symbol, dates):
    cfg = PARAMS["quality"]
    if symbol.endswith(".TW"):
        frame = pd.read_parquet(ROOT / f"{symbol}_TaiwanStockPER.parquet").sort_values("date")
        frame["available"] = pd.to_datetime(frame.date)
        pe = frame.PER.where(frame.PER > 0)
        cutoff = pe.shift().rolling(cfg["pe_history"], min_periods=cfg["pe_min"]).quantile(cfg["pe_quantile"])
        frame["quality"] = (pe <= cutoff) & (frame.PBR > 0)
        fields = frame[["available", "quality"]]
        age = cfg["pe_max_age"]
    else:
        frame = pd.read_parquet(ROOT / f"{symbol}_sec.parquet")
        # 若同日送出多份或後續修訂舊報表，不讓舊財季取代較新的資料。
        periods = pd.to_datetime(frame.end)
        frame = frame[periods == periods.cummax()].copy()
        frame["available"] = pd.to_datetime(frame.filed)
        profit = frame.net_income_quarter.fillna(frame.net_income_year)
        frame["quality"] = frame.liability_ratio.between(0, cfg["max_liabilities"]) & (profit > 0)
        fields = frame[["available", "quality"]]
        age = cfg["filing_max_age"]
    return asof_signal(dates, fields, age).quality.eq(True)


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
