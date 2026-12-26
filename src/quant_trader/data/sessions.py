"""用交易所當地交易日定位日 K。開收盤時刻一律用 UTC 比較。"""

from functools import cache

import exchange_calendars as xc
import pandas as pd

# 依證交所 116 年公告補上僅交割日及補假。https://openapi.twse.com.tw/v1/holidaySchedule/holidaySchedule
TW_CLOSED = pd.to_datetime(["2027-02-02", "2027-02-03", "2027-04-06", "2027-12-24"])


@cache
def schedule(market):
    name = {"TW": "XTAI", "US": "XNYS"}[market]
    days = xc.get_calendar(name).schedule
    return days.drop(TW_CLOSED, errors="ignore") if market == "TW" else days


def following_days(market, last, count=20):
    days = schedule(market)
    if last not in days.index:
        raise ValueError("行情基準日不在交易日曆內")
    following = days.iloc[days.index.get_loc(last) + 1 :][:count]
    if len(following) != count:
        raise ValueError("交易日曆不足，請更新 exchange-calendars")
    return following
