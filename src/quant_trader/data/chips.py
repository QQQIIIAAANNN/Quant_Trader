"""台股籌碼：三大法人每天的買賣超（股），與融資、融券餘額（張）；取自 FinMind，每天晚上公布。"""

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
NOTHING = pd.DataFrame(index=pd.DatetimeIndex([], name="date"), columns=[*FLOWS, *BALANCES], dtype=float)


def net_bought(rows):
    """外資、投信與自營商的買賣超。"""
    if rows.empty:
        return NOTHING[list(FLOWS)]
    who = rows.name.map({name: who for who, names in FLOWS.items() for name in names})
    net = pd.DataFrame(dict(date=pd.to_datetime(rows.date), who=who, net=rows.buy - rows.sell))
    return net.pivot_table(index="date", columns="who", values="net", aggfunc="sum").reindex(columns=list(FLOWS)).fillna(0)


def balances(rows):
    """融資與融券的餘額。"""
    if rows.empty:
        return NOTHING[list(BALANCES)]
    index = pd.DatetimeIndex(pd.to_datetime(rows.date), name="date")
    return pd.DataFrame({name: rows[source].to_numpy(float) for name, source in BALANCES.items()}, index)


def fetch_chips(symbol, since=SINCE):
    asked = dict(data_id=symbol.split(".")[0], start_date=str(since))
    bought = net_bought(finmind("TaiwanStockInstitutionalInvestorsBuySell", **asked))
    return bought.join(balances(finmind("TaiwanStockMarginPurchaseShortSale", **asked)), how="outer")


def path_of(symbol):
    return CACHE / "chips" / f"{_safe_name(symbol)}.parquet"


def chips_for(symbol):
    """只讀快取；美股、大盤與沒有資料的股票回傳空表。"""
    path = path_of(symbol)
    return pd.read_parquet(path) if path.exists() else NOTHING


def update_chips(symbol):
    """行情快照終日之後還沒更新過才重抓，只補最近的部分。"""
    path, saved = path_of(symbol), chips_for(symbol)
    if path.exists() and date.fromtimestamp(path.stat().st_mtime) > END:
        return
    since = saved.index.max() - OVERLAP if len(saved) else pd.Timestamp(SINCE)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([saved[saved.index < since], fetch_chips(symbol, since.date())]).to_parquet(path)
