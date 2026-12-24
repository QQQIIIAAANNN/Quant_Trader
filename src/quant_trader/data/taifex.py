"""期交所的即時報價：台指期與個股期貨在現股開盤前的漲跌。"""

import numpy as np
import pandas as pd
import requests

URL = "https://mis.taifex.com.tw/futures/api/getQuoteList"
QUERY = dict(MarketType="0", SymbolType="F", ExpireMonth="", RowSize="全部", PageNo="", SortColumn="", AscDesc="A")  # 0 是日盤
INDEX_FUTURES = "TXF"
BOARDS = [dict(KindID="1", CID=INDEX_FUTURES), dict(KindID="4", CID="")]  # 台指期、全部個股期貨
TEST, FUTURES_OPEN, STOCKS_OPEN = "083000", "084500", "090000"  # 期貨試撮、期貨開盤、現股開盤


def boards():
    replies = [requests.post(URL, json=QUERY | board, timeout=20) for board in BOARDS]
    for reply in replies:
        reply.raise_for_status()
    return pd.concat([pd.DataFrame(reply.json()["RtData"]["QuoteList"]) for reply in replies])


def opening_moves(rows, now):
    """各期貨代碼今天的漲跌，相對前一日結算價，取成交量最大的合約；now 是台北時間。

    現股開盤前用最新成交價，期貨還沒開盤時用試撮價；現股開盤後改用期貨開盤價，和訓練樣本相同。
    """
    clock = f"{now:%H%M%S}"
    rows = rows[rows.SymbolID.str.endswith("-F") & (rows.CDate == f"{now:%Y%m%d}")]
    number = rows[["COpenPrice", "CLastPrice", "CTestPrice", "CRefPrice", "CTotalVolume"]].apply(pd.to_numeric, errors="coerce").astype(float)
    tested = number.CTestPrice.where(rows.CTestTime.between(TEST, clock))
    traded = number.CLastPrice.where(rows.CTime.between(FUTURES_OPEN, clock))
    price = number.COpenPrice if clock >= STOCKS_OPEN else traded.where(traded > 0).combine_first(tested)
    moves = pd.DataFrame(dict(code=rows.SymbolID.str[:3], volume=number.CTotalVolume.fillna(0), move=np.log(price.where(price > 0) / number.CRefPrice)))
    main = moves.sort_values("volume", ascending=False, kind="stable").drop_duplicates("code")
    return main.dropna().set_index("code").move.to_dict()
