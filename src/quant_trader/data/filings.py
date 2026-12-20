"""沿用研究版電子書解析規則，排除無法還原的更正版本。"""

import re


import pandas as pd

from bs4 import BeautifulSoup
from quant_trader.config import resolve_path

ROOT = resolve_path("data/fundamentals")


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
        filed = pd.Timestamp(y + 1911, m, d)
        if end < filed:
            rows.append(dict(end=end, available=filed, original=cells[10] == "無"))
    return rows


def cached_dates(code):
    rows = []
    for path in ROOT.glob(f"{code}_*_filings.html"):
        rows.extend(parse_reports(path.read_text(encoding="utf-8"), code))
    return dates(rows)


def dates(rows):
    results = {}
    for row in rows:
        end = row["end"]
        if not row["original"] or end in results and results[end] != row["available"]:
            results[end] = None
        else:
            results[end] = row["available"]
    return results
