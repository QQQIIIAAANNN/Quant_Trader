"""台股的處置期間：漲跌或成交過熱的股票，有幾天改成每隔幾分鐘才撮合一次。取自證交所與櫃買中心，開始前就公布。"""

import re

import pandas as pd
import requests

from quant_trader.data.universe import CACHE, END, patient

SOURCES = {  # 網址：日期格式
    "https://www.twse.com.tw/rwd/zh/announcement/punish": "%Y%m%d",
    "https://www.tpex.org.tw/www/zh-tw/bulletin/disposal": "%Y/%m/%d",
}
PATH = CACHE / "dispositions.parquet"
FIRST = pd.Timestamp("2008-01-01")  # 更早只有上櫃股票會分盤撮合，當時還沒有它們的行情
YEAR, OVERLAP = pd.Timedelta(days=365), pd.Timedelta(days=30)
TYPES = dict(code=str, announced="datetime64[ns]", start="datetime64[ns]", end="datetime64[ns]", minutes=int)
NOTHING = pd.DataFrame(columns=list(TYPES)).astype(TYPES)
SPAN = re.compile(r"(\d+/\d+/\d+)\s*[～~]\s*(\d+/\d+/\d+)")
EVERY = re.compile(r"每([\d零一二三四五六七八九十百]+)分鐘")
DIGITS, UNITS = "零一二三四五六七八九", dict(十=10, 百=100)


def number(text):
    """「5」「２０」「二十五」換成整數。"""
    if text.isdecimal():
        return int(text)
    total, digit = 0, 0
    for char in text:
        if char in UNITS:
            total, digit = total + max(digit, 1) * UNITS[char], 0
        else:
            digit = DIGITS.index(char)
    return total + digit


def western(text):
    """民國日期換成西元。"""
    year, month, day = map(int, text.split("/"))
    return pd.Timestamp(year + 1911, month, day)


def parse(reply):
    """只留四碼股票，而且改成分盤撮合的處置；早期的處置多半只預收款券。"""
    table = reply["tables"][0] if "tables" in reply else reply
    found = []
    for row in table.get("data", []):
        code, span, every = row[2].strip(), SPAN.search(f"{row[5]} {row[6]}"), EVERY.search(re.sub(r"\s", "", row[8]))
        if re.fullmatch(r"\d{4}", code) and span and every:
            found.append((code, *map(western, (row[1], *span.groups())), number(every[1])))
    return pd.DataFrame(found, columns=list(TYPES)).astype(TYPES)


def fetch_dispositions(url, since, until):
    """一個交易所在這段期間公布或進行中的處置。"""
    day = SOURCES[url]
    reply = requests.get(url, dict(response="json", startDate=since.strftime(day), endDate=until.strftime(day)), timeout=60)
    if reply.status_code != 200:  # 證交所會隨機拒絕，回傳 307
        raise requests.HTTPError(f"{url} 回傳 {reply.status_code}", response=reply)
    return parse(reply.json())


def merged(saved, found):
    """同一次處置以新抓到的為準；遇到休市日，迄日會往後延。"""
    return pd.concat([saved, found]).drop_duplicates(["code", "announced", "start"], keep="last", ignore_index=True)


def dispositions():
    """只讀快取。"""
    return pd.read_parquet(PATH) if PATH.exists() else NOTHING


def of(symbol, table):
    """一檔股票的處置，由先公布的到後公布的；代號只比對前四碼，上櫃轉上市後才接得起來。"""
    return table[table.code == symbol.split(".")[0]].sort_values("announced")


def update_dispositions():
    """每次抓一年並存檔，中斷後從最後一筆接續。"""
    saved = dispositions()
    since, end = saved.announced.max() - OVERLAP if len(saved) else FIRST, pd.Timestamp(END)
    while since <= end:
        until = min(since + YEAR, end)
        for url in SOURCES:
            saved = merged(saved, patient(fetch_dispositions, url, since, until))
        saved.to_parquet(PATH)
        since = until + pd.Timedelta(days=1)
