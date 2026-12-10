"""交易成本。"""

from quant_trader.models import Market, Side


def trade_cost(market: Market, side: Side, price: float, shares: int, params: dict, is_etf: bool = False) -> float:
    """手續費 + 交易稅 + 滑價，單位為該市場幣別。"""
    raise NotImplementedError("T10")
