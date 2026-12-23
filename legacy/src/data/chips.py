"""台股三大法人買賣超（FinMind API）。

未登入的請求額度很低；設定環境變數 FINMIND_TOKEN（finmindtrade.com 免費註冊）可提高額度。
"""

import logging
import os
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from quant_trader.data.store import cached

log = logging.getLogger(__name__)

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
DATASET = "TaiwanStockInstitutionalInvestorsBuySell"
FLOW_COLUMNS = ["foreign_net", "trust_net", "dealer_net"]
INVESTOR_TO_COLUMN = {
    "Foreign_Investor": "foreign_net",
    "Foreign_Dealer_Self": "foreign_net",
    "Investment_Trust": "trust_net",
    "Dealer_self": "dealer_net",
    "Dealer_Hedging": "dealer_net",
}


def fetch_institutional_flows(ticker: str, start: date, end: date) -> pd.DataFrame:
    """回傳欄位：foreign_net, trust_net, dealer_net（買超股數，負數為賣超）。"""
    response = requests.get(
        FINMIND_URL,
        params={"dataset": DATASET, "data_id": ticker.split(".")[0], "start_date": str(start), "end_date": str(end)},
        headers=_auth_headers(),
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != 200:
        raise ValueError(f"FinMind 錯誤（{ticker}）：{payload.get('msg')}")
    return parse_flows(payload["data"])


def parse_flows(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=FLOW_COLUMNS, index=pd.DatetimeIndex([], name="date"), dtype=float)
    table = pd.DataFrame(rows)
    table["net"] = table["buy"] - table["sell"]
    table["column"] = table["name"].map(INVESTOR_TO_COLUMN)
    flows = table.dropna(subset=["column"]).pivot_table(index="date", columns="column", values="net", aggfunc="sum")
    flows.index = pd.DatetimeIndex(pd.to_datetime(flows.index), name="date")
    return flows.reindex(columns=FLOW_COLUMNS).fillna(0.0).astype(float)


def fetch_flows_many(tickers: list[str], start: date, end: date, cache_dir: Path | None) -> dict[str, pd.DataFrame]:
    """抓取失敗的標的會略過（籌碼分數以 0 計）並記錄警告，不中斷回測；成功的才寫入快取。"""
    flows = {}
    for ticker in dict.fromkeys(tickers):
        try:
            flows[ticker] = cached(
                f"flows_{ticker}_{start}_{end}", lambda t=ticker: fetch_institutional_flows(t, start, end), cache_dir
            )
        except (requests.RequestException, ValueError) as error:
            log.warning("籌碼資料抓取失敗，%s 的籌碼分數以 0 計：%s", ticker, error)
    return flows


def _auth_headers() -> dict[str, str]:
    token = os.environ.get("FINMIND_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}
