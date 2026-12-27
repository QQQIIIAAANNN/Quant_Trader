"""台股籌碼：三大法人每天的買賣超（股），融資、融券餘額（張），與盤後定價交易的委託（張）；取自 FinMind，每天晚上公布。

盤後定價是 14:00～14:30 以當天收盤價撮合；沒成交的買量與賣量，代表收盤後還有多少人想用這個價格買賣。
撮合的價格（price）就是當天實際的收盤價，沒有還原股利與分割。
"""

from datetime import date

import pandas as pd

from quant_trader.data.store import _safe_name
from quant_trader.data.universe import CACHE, END, finmind

SINCE = "2005-01-01"  # 三大法人從 2012-05 起才有
OVERLAP = pd.Timedelta(days=10)  # 融資融券比法人晚公布，更新時重抓最後幾天
FLOWS = dict(
    foreign=["Foreign_Investor", "Foreign_Dealer_Self"], trust=["Investment_Trust"],
    dealer=["Dealer", "Dealer_self", "Dealer_Hedging"],  # 2014-12 起自營商分成自行買賣與避險
)  # fmt: skip
BALANCES = dict(margin="MarginPurchaseTodayBalance", short="ShortSaleTodayBalance")
ORDERS = dict(after_buy="unfilled_buy_volume", after_sell="unfilled_sell_volume", after_done="volume")
AFTER_HOURS = ORDERS | dict(price="price")
NOTHING = pd.DataFrame(index=pd.DatetimeIndex([], name="date"), columns=[*FLOWS, *BALANCES, *AFTER_HOURS], dtype=float)


def net_bought(rows):
    """外資、投信與自營商的買賣超。"""
    if rows.empty:
        return NOTHING[list(FLOWS)]
    who = rows.name.map({name: who for who, names in FLOWS.items() for name in names})
    net = pd.DataFrame(dict(date=pd.to_datetime(rows.date), who=who, net=rows.buy - rows.sell))
    return net.pivot_table(index="date", columns="who", values="net", aggfunc="sum").reindex(columns=list(FLOWS)).fillna(0)


def picked(rows, columns):
    """只取需要的欄位。columns：{名稱: 來源欄位}。"""
    if rows.empty:
        return NOTHING[list(columns)]
    index = pd.DatetimeIndex(pd.to_datetime(rows.date), name="date")
    return pd.DataFrame({name: rows[source].to_numpy(float) for name, source in columns.items()}, index)


def fetch_chips(symbol, since=SINCE):
    asked = dict(data_id=symbol.split(".")[0], start_date=str(since))
    bought = net_bought(finmind("TaiwanStockInstitutionalInvestorsBuySell", **asked))
    held = picked(finmind("TaiwanStockMarginPurchaseShortSale", **asked), BALANCES)
    ordered = picked(finmind("TaiwanStockAfterHoursFixedPriceTrading", **asked), AFTER_HOURS)
    return bought.join([held, ordered], how="outer")


def path_of(symbol):
    return CACHE / "chips" / f"{_safe_name(symbol)}.parquet"


def chips_for(symbol):
    """只讀快取；美股、大盤與沒有資料的股票回傳空表。"""
    path = path_of(symbol)
    return pd.read_parquet(path) if path.exists() else NOTHING


def update_chips(symbol):
    """行情快照終日之後還沒更新過才重抓，只補最近的部分；檔案缺少新增的欄位時整檔重抓。"""
    path, saved = path_of(symbol), chips_for(symbol)
    if not saved.columns.equals(NOTHING.columns):
        saved = NOTHING
    elif path.exists() and date.fromtimestamp(path.stat().st_mtime) > END:
        return
    since = saved.index.max() - OVERLAP if len(saved) else pd.Timestamp(SINCE)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([saved[saved.index < since], fetch_chips(symbol, since.date())]).to_parquet(path)
