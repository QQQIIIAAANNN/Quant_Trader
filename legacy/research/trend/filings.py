"""台股採財報電子書實際上傳日。缺日期及曾更正的報表不推算公布日。"""
import re
import time

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from bs4 import BeautifulSoup

from quant_trader.data.chips import FINMIND_URL, _auth_headers
from research.trend.fundamentals import END, ROOT, SETTINGS, UNIVERSE, download, tradable_tickers

URL = "https://doc.twse.com.tw/server-java/t57sb01"


SESSION = requests.Session()
SESSION.mount(URL, HTTPAdapter(max_retries=Retry(total=2, backoff_factor=3, status_forcelist=(502, 503, 504),
                                                respect_retry_after_header=False)))


def parse_reports(html, code):
    rows = []
    for tr in BeautifulSoup(html, "html.parser").find_all("tr"):
        cells = [td.get_text(strip=True) for td in tr.find_all("td", recursive=False)]
        if len(cells) < 11 or cells[0] != code or cells[2] != "財務報告書":
            continue
        match = re.fullmatch(rf"(\d{{4}})0([1-4])_{code}_AI1\.pdf", cells[7], re.I)
        stamp = re.match(r"(\d{2,3})/(\d{1,2})/(\d{1,2})", cells[9])
        if not match or not stamp:
            continue
        y, m, d = map(int, stamp.groups())
        end = pd.Timestamp(int(match[1]), int(match[2]) * 3, 1) + pd.offsets.MonthEnd()
        filed = pd.Timestamp(y+1911, m, d)
        if end < filed:
            rows.append(dict(end=end, available=filed, original=cells[10] == "無"))
    return rows


def collect(code, year):
    path = ROOT / f"{code}_{year}_filings.html"
    if not path.exists():
        time.sleep(3)
        r = SESSION.get(URL, params=dict(step=1, colorchg=1, co_id=code, year=year-1911, seamon="", mtype="A"),
                         timeout=35)
        r.raise_for_status()
        html = r.content.decode("cp950", errors="replace")
        if not parse_reports(html, code):
            raise ValueError(f"{code} {year} 無可辨識的合併財報")
        path.write_text(html, encoding="utf-8")
    return parse_reports(path.read_text(encoding="utf-8"), code)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    start = int(SETTINGS["backtest"]["out_of_sample"][0][:4])-2
    symbols = [s for s in tradable_tickers(UNIVERSE) if s.endswith((".TW", ".TWO"))]
    for symbol in symbols:
        for dataset in ["TaiwanStockCashFlowsStatement", "TaiwanStockFinancialStatements"]:
            path = ROOT / f"{symbol}_{dataset}.json"
            raw = download(path, FINMIND_URL, params=dict(dataset=dataset, data_id=symbol.split(".")[0],
                           start_date=SETTINGS["data"]["history_start"], end_date=END), headers=_auth_headers())
            pd.DataFrame(raw["data"]).to_parquet(path.with_suffix(".parquet"), index=False)
    for year in range(int(END[:4]), start-1, -1):
        for symbol in symbols:
            try:
                rows = collect(symbol.split(".")[0], year)
                print(symbol, year, len(rows), flush=True)
            except (ValueError, requests.RequestException) as exc:
                print("缺申報時間", symbol, year, type(exc).__name__, flush=True)
                if isinstance(exc, requests.HTTPError) and exc.response.status_code in (403, 429):
                    raise


if __name__ == "__main__":
    main()
