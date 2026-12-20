"""凍結 FinMind 原始分類。美股和缺資料期間不套用台股籌碼。"""
from concurrent.futures import ThreadPoolExecutor
import time
from io import BytesIO
from zipfile import ZipFile

import pandas as pd
import requests

from quant_trader.data.chips import DATASET, FINMIND_URL, _auth_headers
from quant_trader.config import CONFIG_DIR, load_yaml, resolve_path

BASE = load_yaml(CONFIG_DIR / "indexed.yaml")
ROOT = resolve_path("data/joint")
TOTAL = "TaiwanStockTotalInstitutionalInvestors"
MARGIN = "TaiwanStockMarginPurchaseShortSale"


def download(dataset, symbol, start, end):
    params = dict(dataset=dataset, start_date=str(start), end_date=str(end))
    if dataset != TOTAL:
        params["data_id"] = symbol.split(".")[0]
    response = requests.get(FINMIND_URL, params=params, headers=_auth_headers(), timeout=75)
    response.raise_for_status()
    data = response.json()
    if data.get("status") != 200 or not data.get("data"):
        raise ValueError(f"{dataset} {symbol} 無資料")
    rows = pd.DataFrame(data["data"])
    rows["date"] = pd.to_datetime(rows.date)
    if dataset != TOTAL and set(rows.stock_id.astype(str)) != {params["data_id"]}:
        raise ValueError("個股代碼不一致")
    return rows.sort_values("date")


def path(dataset, symbol):
    return ROOT / BASE["end"] / f"{dataset}_{symbol}.parquet"


def margin_snapshot(symbol):
    """FinMind 缺漏時可取原 broad 快照的官方融資融券欄位，股換為張。"""
    archive = resolve_path("data/broad/tw.zip")
    if not archive.exists():
        return None
    mapping = {"margin_buy": "MarginPurchaseBuy", "margin_sell": "MarginPurchaseSell",
               "short_sell": "ShortSaleSell", "short_cover": "ShortSaleBuy"}
    parts = []
    with ZipFile(archive) as z:
        for item in z.namelist():
            if "/margin/date=" in item and item.endswith(".parquet"):
                data = pd.read_parquet(BytesIO(z.read(item)), columns=["symbol", "trade_date", "unit", *mapping])
                use = (data.symbol == symbol.replace(".TW", ".TWSE")) & (data.unit == "shares")
                parts.append(data.loc[use])
    if not parts:
        return None
    data = pd.concat(parts, ignore_index=True)
    cols = data[list(mapping)].rename(columns=mapping) / 1000
    return cols.assign(date=pd.to_datetime(data.trade_date), source="broad")


def acquire(task):
    dataset, symbol = task
    dest = path(dataset, symbol)
    if dest.is_file():
        return
    try:
        try:
            rows = download(dataset, symbol, "2012-01-01", BASE["end"])
        except (ValueError, requests.RequestException):
            rows = margin_snapshot(symbol) if dataset == MARGIN else None
            if rows is None or rows.empty:
                raise
            print(f"{symbol} 僅取得 broad 短期融資融券，未涵蓋期間保留缺值", flush=True)
        temp = dest.with_suffix(".tmp")
        rows.to_parquet(temp, index=False)
        temp.replace(dest)
        print(symbol, dataset, len(rows), rows.date.min().date(), rows.date.max().date(), flush=True)
    except (ValueError, requests.RequestException) as exc:
        print("失敗", symbol, dataset, type(exc).__name__, flush=True)
    time.sleep(1)


if __name__ == "__main__":
    tw = BASE["markets"]["TW"]
    (ROOT / BASE["end"]).mkdir(parents=True, exist_ok=True)
    tasks = [(TOTAL, tw["index"])] + [(d, s) for s in tw["symbols"] for d in [DATASET, MARGIN]]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(acquire, tasks))
    if any(not path(*t).exists() for t in tasks):
        raise SystemExit("部分來源缺漏，重跑可續抓")
