"""依兩交易所普通股成交金額排名與產業廣度辨識共振。"""
import pandas as pd

from . import roc_date

SOURCES = {
    "上市行情": "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL",
    "上市公司": "https://openapi.twse.com.tw/v1/opendata/t187ap03_L",
    "上櫃行情": "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes",
    "上櫃公司": "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O",
}

INDUSTRY = {
    "01": "水泥", "02": "食品", "03": "塑膠", "04": "紡織纖維", "05": "電機機械",
    "06": "電器電纜", "08": "玻璃陶瓷", "09": "造紙", "10": "鋼鐵", "11": "橡膠",
    "12": "汽車", "14": "建材營造", "15": "航運", "16": "觀光餐旅", "17": "金融保險",
    "18": "貿易百貨", "20": "其他", "21": "化學", "22": "生技醫療", "23": "油電燃氣",
    "24": "半導體", "25": "電腦及週邊設備", "26": "光電", "27": "通信網路",
    "28": "電子零組件", "29": "電子通路", "30": "資訊服務", "31": "其他電子",
    "32": "文化創意", "33": "農業科技", "35": "綠能環保", "36": "數位雲端",
    "37": "運動休閒", "38": "居家生活",
}


def listings(data, market):
    quotes = pd.DataFrame(data[market + "行情"]).rename(columns={
        "SecuritiesCompanyCode": "Code", "CompanyName": "Name", "TransactionAmount": "TradeValue",
        "Close": "ClosingPrice", "High": "HighestPrice", "Low": "LowestPrice",
    })
    companies = pd.DataFrame(data[market + "公司"]).rename(columns={
        "SecuritiesCompanyCode": "Code", "公司代號": "Code",
        "SecuritiesIndustryCode": "Industry", "產業別": "Industry", "出表日期": "Date",
    })
    if quotes.Date.nunique() != 1 or companies.Date.nunique() != 1:
        raise ValueError(f"{market}來源混有不同日期")
    day = roc_date(quotes.Date.iloc[0])
    if roc_date(companies.Date.iloc[0]) != day:
        raise ValueError(f"{market}公司與行情日期不一致")
    firms = companies[companies.Industry != "91"]
    stocks = quotes.merge(firms[["Code", "Industry"]], on="Code", validate="one_to_one")
    if stocks.empty or len(stocks) < .95 * len(firms):
        raise ValueError(f"{market}行情涵蓋不足")
    stocks["sector"] = stocks.Industry.map(INDUSTRY).fillna("產業 " + stocks.Industry)
    for col in ["TradeValue", "ClosingPrice", "Change", "HighestPrice", "LowestPrice"]:
        stocks[col] = pd.to_numeric(stocks[col], errors="coerce")
    reference = stocks.ClosingPrice - stocks.Change
    stocks["ret"] = stocks.Change / reference.where(reference > 0)
    stocks["active"] = (stocks.HighestPrice > stocks.LowestPrice) & (stocks.ret > 0)
    stocks["market"] = market
    stocks["date"] = day.isoformat()
    cols = ["date", "market", "Code", "Name", "sector", "TradeValue", "ret", "active"]
    return stocks.loc[(stocks.TradeValue > 0) & (stocks.ClosingPrice > 0), cols]


def rank(data, top_n=50):
    stocks = pd.concat([listings(data, m) for m in ("上市", "上櫃")], ignore_index=True)
    if stocks.date.nunique() != 1 or stocks.Code.duplicated().any() or stocks.market.nunique() != 2:
        raise ValueError("兩市場行情日期不一致、資料缺漏或代號重複")
    stocks = stocks.sort_values(["TradeValue", "Code"], ascending=[False, True]).reset_index(drop=True)
    stocks["rank"] = stocks.index + 1
    leaders = stocks.head(top_n)
    total, top = stocks.TradeValue.sum(), leaders.TradeValue.sum()
    sectors = []
    for sector, group in stocks.groupby("sector"):
        front = group[group["rank"] <= top_n]
        ret = group.ret.dropna()
        value = group.TradeValue.sum()
        dominance = group.TradeValue.max() / value
        breadth = (ret > 0).mean()
        rising = front[front.active]
        strong = (len(rising) >= 2 and dominance < .5 and breadth > .5
                  and len(ret) >= .9 * len(group) and ret.median() > 0)
        sectors.append(dict(date=group.date.iloc[0], sector=sector, amount=value, share=value/total,
                            top_count=len(front), top_share=front.TradeValue.sum()/top,
                            dominance=dominance, valid=len(ret), count=len(group), breadth=breadth,
                            median=ret.median(), strong=strong, leaders="、".join(rising.Name.head(3))))
    return stocks, pd.DataFrame(sectors).sort_values(["top_share", "share"], ascending=False)
