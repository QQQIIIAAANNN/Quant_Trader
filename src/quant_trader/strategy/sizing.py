"""部位大小。"""

from quant_trader.models import Market


def position_size(equity: float, entry: float, stop: float, market: Market, params: dict) -> int:
    """單筆風險 ÷ 每股風險，且不超過單檔上限。台股允許零股。"""
    raise NotImplementedError("T08")


def available_slots(open_positions: int, chain_counts: dict[str, int], chain: str | None, params: dict) -> bool:
    """是否還能再開新倉（總檔數與同鏈檔數上限）。"""
    raise NotImplementedError("T08")
