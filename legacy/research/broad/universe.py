"""依可核對的兩地掛牌名單計算覆蓋率。只輸出研究設定，原始來源留在本機。"""
import csv
import json
import math
import re
from datetime import datetime
from io import StringIO

import pandas as pd
import yaml

from quant_trader.config import CONFIG_DIR, load_yaml
from quant_trader.monitor import roc_date
from quant_trader.monitor.run import fetch
from quant_trader.monitor.turnover import INDUSTRY, SOURCES

CFG = load_yaml(CONFIG_DIR / "broad.yaml")
DIRECTORY = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt"
FUNDS = {
    "ITOT": "239724/ishares-core-s-p-total-u-s-stock-market-etf",
    "IWV": "239714/ishares-russell-3000-etf",
    "IWC": "239716/ishares-micro-cap-etf",
}
NON_STOCK = (r"\b(?:Warrants?|Rights?|Units?|Preferred|Preference|Notes?|Debentures?|Bonds?|"
             r"Debt|ETN|Fund|ETF|Series [A-Z] Depositary)\b")


def taiwan(data):
    frames, dates = [], {}
    for board, suffix in (("上市", ".TW"), ("上櫃", ".TWO")):
        firms = pd.DataFrame(data[board + "公司"]).rename(columns={
            "公司代號": "code", "SecuritiesCompanyCode": "code", "產業別": "industry",
            "SecuritiesIndustryCode": "industry", "已發行普通股數或TDR原股發行股數": "shares",
            "IssueShares": "shares", "出表日期": "Date",
        })
        quotes = pd.DataFrame(data[board + "行情"]).rename(columns={
            "Code": "code", "SecuritiesCompanyCode": "code", "ClosingPrice": "price", "Close": "price",
        })
        for key, table in (("公司", firms), ("行情", quotes)):
            dates[board + key] = roc_date(table.Date.unique().item())
        firms = firms[firms.industry != "91"]
        table = firms.merge(quotes[["code", "price"]], how="left", on="code", validate="one_to_one")
        cap = pd.to_numeric(table.price, errors="coerce") * pd.to_numeric(table.shares, errors="coerce")
        frames.append(pd.DataFrame(dict(symbol=table.code + suffix, sector=table.industry.map(INDUSTRY)
                                       .fillna("產業 " + table.industry), priority=cap.where(cap > 0))))
    if dates["上市行情"] != dates["上櫃行情"]:
        raise ValueError("上市與上櫃行情日期不同")
    return pd.concat(frames, ignore_index=True), dates


def holdings(text):
    lines = text.splitlines()
    stamp = next(csv.reader([next(s for s in lines if s.startswith("Fund Holdings as of,"))]))[1]
    # 不依賴作業系統英文月份語系。
    day = pd.Timestamp(stamp).date()
    start = next(i for i, line in enumerate(lines) if line.startswith("Ticker,"))
    rows = list(csv.DictReader(lines[start:]))
    stocks = [dict(symbol=r["Ticker"].replace(" ", "-"), sector=r["Sector"],
                   priority=float(r["Market Value"].replace(",", "")))
              for r in rows if r.get("Asset Class") == "Equity" and r.get("Sector")]
    return pd.DataFrame(stocks).sort_values("priority", ascending=False), day


def america(directory, funds):
    date = re.search(r"File Creation Time:\s*(\d{8})", directory)
    if not date:
        raise ValueError("美股掛牌名單缺日期")
    dates = {"Nasdaq": datetime.strptime(date[1], "%m%d%Y").date()}
    listing = pd.read_csv(StringIO(directory), sep="|", keep_default_na=False)
    mask = (listing["Nasdaq Traded"].eq("Y") & listing.ETF.eq("N") & listing["Test Issue"].eq("N")
            & listing.Symbol.str.fullmatch(r"[A-Z]+(?:\.[A-Z])?")
            & ~listing["Security Name"].str.contains(NON_STOCK, case=False))
    symbols = listing.loc[mask, "Symbol"].str.replace(".", "-", regex=False)
    ranked = []
    for name in FUNDS:
        frame, dates[name] = holdings(funds[name])
        # 各基金規模不同，分層後才依同一基金的持有市值降序。
        ranked.append(frame)
    ranks = pd.concat(ranked).drop_duplicates("symbol")
    ranks = ranks[ranks.priority > 0].copy()
    ranks["priority"] = range(len(ranks), 0, -1)
    return symbols.to_frame("symbol").merge(ranks, how="left", validate="one_to_one"), dates


def choose(frame, dates, market, cfg=CFG):
    if not .5 <= cfg["coverage"] <= 1:
        raise ValueError("各市場覆蓋率須介於 50% 至 100%")
    if (max(dates.values()) - min(dates.values())).days > cfg["max_source_gap_days"]:
        raise ValueError("來源日期差距過大")
    if frame.symbol.duplicated().any() or len(frame) < cfg["minimum_listings"][market]:
        raise ValueError(f"{market} 名單重複或來源不完整")
    n = math.ceil(len(frame) * cfg["coverage"])
    valid = frame.dropna(subset=["priority", "sector"]).sort_values(["priority", "symbol"], ascending=[False, True])
    if len(valid) < n:
        raise ValueError(f"{market} 可排序股票只有 {len(valid)}/{len(frame)}，保留原設定")
    meta = dict(listed=len(frame), ranked=len(valid), selected=n,
                sources={k: v.isoformat() for k, v in dates.items()})
    return valid.head(n), meta


def build(tw, us, cfg=CFG):
    base = load_yaml(CONFIG_DIR / "universe.yaml")
    result = {k: base[k] for k in ("market_index", "macro")}
    result.update(minimum_sessions=cfg["minimum_sessions"], coverage={}, chains={})
    for market, source in (("TW", tw), ("US", us)):
        stocks, meta = choose(*source, market, cfg)
        result["coverage"][market] = meta
        for sector, group in stocks.groupby("sector", sort=False):
            result["chains"][market + "_" + sector] = dict(
                name=sector, leaders=group.symbol.tolist() if market == "US" else [],
                tw_followers=group.symbol.tolist() if market == "TW" else [])
    return result


def main():
    tw = taiwan({name: json.loads(fetch(url)) for name, url in SOURCES.items()})
    us = america(fetch(DIRECTORY).decode("utf-8-sig"), {
        name: fetch(f"https://www.ishares.com/us/products/{path}/latest-holdings.csv").decode("utf-8-sig")
        for name, path in FUNDS.items()})
    result = build(tw, us)
    path = CONFIG_DIR / "universe_broad.yaml"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(result, allow_unicode=True, sort_keys=False, width=112,
                                  default_flow_style=None), encoding="utf-8")
    tmp.replace(path)
    print(result["coverage"])


if __name__ == "__main__":
    main()
