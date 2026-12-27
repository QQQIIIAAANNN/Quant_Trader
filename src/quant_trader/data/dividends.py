"""台股已公告的除權息。當天的開盤參考價會先扣掉股利，所以前一天的預測也要從參考價出發。"""

from quant_trader.data.universe import finmind

SOURCES = dict(Cash=["CashEarningsDistribution", "CashStatutorySurplus"], Stock=["StockEarningsDistribution", "StockStatutorySurplus"])
PAR = 10  # 股票股利以每股面額計算


def reference_ratio(symbol, close, day):
    """day 的開盤參考價是前一日收盤價 close 的幾倍；沒有除權息是 1，現金增資不計。"""
    day = f"{day:%Y-%m-%d}"
    told = finmind("TaiwanStockDividend", data_id=symbol.split(".")[0], start_date=day)
    if told.empty:
        return 1.0
    cash, stock = (told.loc[told[f"{kind}ExDividendTradingDate"] == day, paid].to_numpy().sum() for kind, paid in SOURCES.items())
    return (1 - cash / close) / (1 + stock / PAR)
