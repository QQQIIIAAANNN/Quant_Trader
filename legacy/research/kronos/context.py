"""預測頁的獨立觀察欄。產業與法人從不送入價格模型。"""
from datetime import timedelta
import json
import logging
from time import sleep

import pandas as pd
import requests

from quant_trader.config import resolve_path
from quant_trader.data.chips import FLOW_COLUMNS, fetch_institutional_flows
from quant_trader.data.store import cached
from quant_trader.models import Market
from quant_trader.monitor.run import fetch
from research.kronos.chart import ROOT, calendar


VENUES = {
    "上市": ("https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={day}&type=ALLBUT0999&response=json",
           "證券代號", "成交金額"),
    "上櫃": ("https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes?date={day}&id=&response=json",
           "代號", "成交金額(元)"),
}


def amounts(data, day, market):
    _, code, value = VENUES[market]
    if data.get("date") != day.strftime("%Y%m%d"):
        raise ValueError("成交日期錯誤")
    for table in data["tables"]:
        fields = table.get("fields", [])
        if code not in fields or value not in fields:
            continue
        df = pd.DataFrame(table["data"], columns=fields)[[code, value]]
        df.columns = ["Code", "TradeValue"]
        df["TradeValue"] = pd.to_numeric(df.TradeValue.str.replace(",", "", regex=False), errors="coerce")
        return df.assign(market=market)
    raise ValueError("查無交易所成交金額")


def download(day, market):
    stamp = day.strftime("%Y%m%d" if market == "上市" else "%Y/%m/%d")
    url = VENUES[market][0].format(day=stamp)
    sleep(1)
    return amounts(json.loads(fetch(url)), day, market)


def shares(roster, quotes):
    rows = roster[["Code", "market", "sector"]].merge(
        quotes, on=["Code", "market"], how="left", validate="one_to_one")
    if rows.TradeValue.notna().mean() < .95 or rows.TradeValue.sum() <= 0:
        raise ValueError("產業快照配對不足")
    return rows.groupby("sector").TradeValue.sum(min_count=1) / rows.TradeValue.sum()


def rotation(day):
    """固定用當日合格股回看歷史成交占比。只作當下橫斷面比較。"""
    path = resolve_path("data/monitor") / str(day.date()) / "stocks.csv"
    if not path.exists():
        return {}
    roster = pd.read_csv(path, dtype={"Code": str})
    if not roster.date.eq(str(day.date())).all():
        raise ValueError("監控資料日期錯誤")
    baseline = roster.groupby("sector").TradeValue.sum() / roster.TradeValue.sum()
    cal = calendar(Market.TW)
    previous = cal.sessions_in_range(cal.session_offset(day, -20), cal.previous_session(day))
    history = {}
    for stamp in reversed(previous):
        try:
            dfs = [cached(f"{stamp.date()}_{name}", lambda: download(stamp, name),
                          ROOT / "amounts") for name in VENUES]
            history[stamp] = shares(roster, pd.concat(dfs))
        except (ValueError, KeyError, requests.RequestException) as exc:
            logging.warning("缺少 %s 成交占比 %s", stamp.date(), type(exc).__name__)
    table = pd.DataFrame(history).reindex(columns=previous)
    out = {}
    for row in roster.itertuples():
        sector = row.sector
        info = dict(sector=sector, rank=row.rank, share=baseline[sector])
        for n in (5, 20):
            prior = table.reindex(index=[sector]).iloc[0, -n:]
            if prior.notna().all():
                info[f"delta{n}"] = baseline[sector] - prior.mean()
        out[row.Code + ".TW"] = info
    return out


def flows_for(symbol, day):
    """當日未公布時仍保留已知歷史給策略，不能把不完整的一天存成快取。"""
    flows = None

    def get():
        nonlocal flows
        flows = fetch_institutional_flows(symbol, day.date() - timedelta(days=45), day.date())
        if day not in flows.index or flows.loc[day, FLOW_COLUMNS].isna().any():
            raise ValueError("當日法人資料尚未公布")
        return flows

    try:
        flows = cached("chips_" + symbol, get, ROOT / str(day.date()))
    except (KeyError, ValueError, requests.RequestException) as exc:
        logging.warning("%s 法人資料缺漏 %s", symbol, type(exc).__name__)
        return flows, None
    cal = calendar(Market.TW)
    sessions = cal.sessions_in_range(cal.session_offset(day, -19), day)
    return flows, flow_summary(flows.reindex(index=sessions, columns=FLOW_COLUMNS))


def flow_summary(flows):
    result = []
    for key in FLOW_COLUMNS:
        series = flows[key]
        if len(series) < 20 or series.isna().any():
            return None
        streak = 0
        for value in series.iloc[::-1]:
            if value == 0 or value * streak < 0:
                break
            streak += 1 if value > 0 else -1
        result.append([round(float(series.tail(n).sum()/1000), 1) for n in [1, 5, 20]] + [streak])
    return result
