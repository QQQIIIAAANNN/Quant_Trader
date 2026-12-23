"""分來源、分版本保存。讀取永不自動下載。"""

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

from quant_trader.data.chips import FINMIND_URL, _auth_headers
from quant_trader.data.events import ciks, get_json, local, universe
from quant_trader.data.filings import ROOT, cached_dates

DATASETS = {
    "MonthRevenue": 2002,
    "FinancialStatements": 2000,
    "BalanceSheet": 2000,
    "CashFlowsStatement": 2000,
    "PER": 2005,
    "DividendResult": 2003,
    "Dividend": 2003,
}
KEYS = ["symbol", "kind", "period", "available_at", "source_id"]
NY = "America/New_York"


def deadline(period):
    y = period.year
    month, day = {1: (5, 15), 2: (8, 14), 3: (11, 14), 4: (3, 31)}[period.quarter]
    return pd.Timestamp(y + int(period.quarter == 4), month, day)


def taiwan(symbol, kind, rows, dates):
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("來源無資料")
    if kind in ("BalanceSheet", "FinancialStatements", "CashFlowsStatement"):
        if "published_at" in frame:
            frame["published_at"] = frame.published_at.fillna("")
        frame = frame.pivot_table(
            index=["date", "published_at"] if "published_at" in frame else "date",
            columns="type",
            values="value",
            aggfunc="last",
        ).reset_index()
    result = []
    for row in frame.to_dict("records"):
        period = pd.Timestamp(row["date"])
        if kind == "MonthRevenue":
            period = pd.Timestamp(
                int(row["revenue_year"]), int(row["revenue_month"]), 1
            )
            day = period + pd.DateOffset(months=1, day=10)
            period += pd.offsets.MonthEnd()
        elif kind in ("PER", "DividendResult"):
            day = period
        elif kind == "Dividend":
            # 股利政策表：period 為除權息交易日，可得時間為該日期的公告時間
            ex = row.get("CashExDividendTradingDate") or row.get("StockExDividendTradingDate")
            if not ex or not row.get("AnnouncementDate"):
                continue
            period = pd.Timestamp(ex)
            row["published_at"] = f"{row['AnnouncementDate']} {row.get('AnnouncementTime') or '23:59:59'}"
            day = None
        else:
            # 2015 起優先用電子書實際申報日；沒有快取時退回法定期限（逾期申報極少，屬保守近似）
            day = dates.get(period, deadline(period)) if period.year >= 2015 else deadline(period)
        stamp = row.get("published_at")
        if pd.notna(stamp) and stamp != "":
            available = local(stamp)
            if len(str(stamp)) == 10:
                available += pd.Timedelta(hours=23, minutes=59, seconds=59)
        elif day is not None:
            available = local(day) + pd.Timedelta(hours=23, minutes=59, seconds=59)
        else:
            continue
        if kind != "Dividend" and available.date() < period.date():
            continue
        result.append(
            dict(
                row,
                symbol=symbol,
                kind=kind,
                period=period,
                available_at=available,
                source_id=f"{symbol}:{kind}:{period.date()}:{available.isoformat()}",
            )
        )
    return pd.DataFrame(result)


TAGS = {
    "Assets": "assets",
    "Liabilities": "liabilities",
    "StockholdersEquity": "equity",
    "NetIncomeLoss": "net_income",
    "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue",
    "Revenues": "revenues",
    "NetCashProvidedByUsedInOperatingActivities": "operating_cash",
    "PaymentsToAcquirePropertyPlantAndEquipment": "capex",
    "EarningsPerShareDiluted": "eps_raw",
}


def companyfacts(symbol, payload, accepted):
    facts = payload["facts"]["us-gaap"]
    records = {}
    for tag, name in TAGS.items():
        unit = "USD/shares" if name == "eps_raw" else "USD"
        for item in facts.get(tag, {}).get("units", {}).get(unit, []):
            if item["form"] not in ("10-Q", "10-K", "10-Q/A", "10-K/A"):
                continue
            end = pd.Timestamp(item["end"])
            days = (end - pd.Timestamp(item.get("start", end))).days
            if days and not (75 <= days <= 105 or 345 <= days <= 380):
                continue
            acc = item["accn"]
            stamp = accepted.get(acc)
            if not stamp:
                stamp = pd.Timestamp(item["filed"] + " 23:59:59", tz=NY)
            row = records.setdefault(
                (acc, end),
                dict(
                    symbol=symbol,
                    kind="SEC",
                    period=end,
                    source_id=acc,
                    available_at=local(stamp),
                    form=item["form"],
                ),
            )
            row[name + ("_year" if days > 300 else "")] = item["val"]
    frame = pd.DataFrame(records.values())
    if frame.empty:
        raise ValueError("無可用申報")
    return frame[
        frame.period == frame.groupby("source_id").period.transform("max")
    ].copy()


def adjust_eps(frame, splits, cutoff):
    """拆股表與行情同口徑，僅納入查詢時已生效的拆股。"""
    for col in ("eps_raw", "eps_raw_year"):
        if col not in frame:
            continue
        adjusted = frame[col].astype(float).copy()
        for stamp, ratio in splits:
            effective = local(stamp)
            if pd.isna(effective) or pd.isna(ratio) or ratio <= 0:
                raise ValueError("拆股倍數錯誤")
            if effective <= cutoff:
                adjusted.loc[frame.available_at < effective] /= ratio
        frame[col.replace("eps_raw", "eps_diluted")] = adjusted
    return frame


def load(market, symbols, as_of):
    market = getattr(market, "value", market)
    cutoff = local(as_of)
    frames = []
    for symbol in dict.fromkeys(symbols):
        if (
            Path(symbol).name != symbol
            or symbol in {"", ".."}
            or market not in ("TW", "US")
        ):
            raise ValueError(symbol)
        folder = ROOT / market / symbol
        for path in folder.glob("*.parquet"):
            f = pd.read_parquet(path)
            f = f.loc[f.available_at <= cutoff].copy()
            if market == "US":
                ledger = folder / "splits.csv"
                splits = (
                    pd.read_csv(ledger)[["effective_at", "ratio"]].values
                    if ledger.exists()
                    else []
                )
                f = adjust_eps(f, splits, cutoff)
                f["split_verified"] = ledger.exists()
            frames.append(f)
    if not frames:
        return pd.DataFrame(columns=KEYS)
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["available_at", "symbol", "period"])
        .reset_index(drop=True)
    )


def refresh(market, symbol, kind, cik=None):
    folder = ROOT / market / symbol
    folder.mkdir(parents=True, exist_ok=True)
    if market == "TW":
        code = symbol.split(".")[0]
        r = requests.get(
            FINMIND_URL,
            params=dict(
                dataset="TaiwanStock" + kind,
                data_id=code,
                start_date=f"{DATASETS[kind]}-01-01",
            ),
            headers=_auth_headers(),
            timeout=60,
        )
        r.raise_for_status()
        frame = taiwan(symbol, kind, r.json()["data"], cached_dates(code))
    else:
        recent = get_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")[
            "filings"
        ]["recent"]
        accepted = dict(zip(recent["accessionNumber"], recent["acceptanceDateTime"]))
        facts = get_json(
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
        )
        frame = companyfacts(symbol, facts, accepted)
    if frame.empty:
        raise ValueError("無可用日期")
    path = folder / f"{kind}.parquet"
    if path.exists():
        old = pd.read_parquet(path)
        frame = pd.concat([old, frame], ignore_index=True).drop_duplicates(
            "source_id", keep="first"
        )
    temp = path.with_suffix(".tmp")
    frame.to_parquet(temp, index=False)
    temp.replace(path)
    return len(frame)


def write_splits(symbol):
    """以 Yahoo 拆股紀錄寫出拆股帳本；除權日開盤生效。沒有拆股也寫空帳本，代表已核對。"""
    import yfinance as yf

    events = yf.Ticker(symbol).splits
    if events is None:
        raise ValueError("查無拆股紀錄")
    index = pd.DatetimeIndex(events.index)
    days = index.tz_localize(None) if index.tz is not None else index
    ledger = pd.DataFrame(
        dict(
            effective_at=[pd.Timestamp(d.date()).tz_localize(NY) + pd.Timedelta(hours=9, minutes=30) for d in days],
            ratio=events.astype(float).to_numpy(),
        )
    )
    folder = ROOT / "US" / symbol
    folder.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(folder / "splits.csv", index=False)
    return len(ledger)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("market", choices=["TW", "US"])
    parser.add_argument("symbols", nargs="*")
    args = parser.parse_args()
    mapping = ciks() if args.market == "US" else {}
    failures = 0
    for s in args.symbols or universe()[args.market]:
        for kind in DATASETS if args.market == "TW" else ["SEC"]:
            time.sleep(0.4)
            try:
                print(
                    s, kind, refresh(args.market, s, kind, mapping.get(s)), flush=True
                )
                if args.market == "US":
                    print(s, "splits", write_splits(s), flush=True)
            except (requests.RequestException, ValueError, KeyError, TypeError) as e:
                print(s, kind, type(e).__name__, flush=True)
                failures += 1
                if isinstance(e, requests.HTTPError) and e.response.status_code in (
                    402,
                    429,
                ):
                    return 1
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
