"""交易成本。"""

from quant_trader.models import Market, Side


def trade_cost(market: Market, side: Side, price: float, shares: int | float, params: dict, is_etf: bool = False) -> float:
    """手續費 + 交易稅 + 滑價，單位為該市場幣別。params 為 costs.tw 或 costs.us。"""
    value = price * shares
    if value <= 0:
        return 0.0
    if market is Market.US:
        return value * (params["commission"] + params["slippage"])

    fee = max(value * params["commission"] * params["discount"], params["min_fee"])
    tax = value * (params["tax_etf"] if is_etf else params["tax_stock"]) if side is Side.SELL else 0.0
    return fee + tax + value * params["slippage"]
