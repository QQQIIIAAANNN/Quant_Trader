"""部位大小。"""

import math


def position_size(equity: float, entry: float, stop: float, params: dict) -> int:
    """單筆風險 ÷ 每股風險，且不超過單檔上限。台股允許零股，故以股為單位。"""
    risk_per_share = entry - stop
    if entry <= 0 or risk_per_share <= 0:
        return 0
    by_risk = equity * params["risk_per_trade"] / risk_per_share
    by_cap = equity * params["max_position_pct"] / entry
    return max(0, math.floor(min(by_risk, by_cap)))


def has_slot(open_positions: int, chain_counts: dict[str, int], chain: str | None, params: dict) -> bool:
    """是否還能再開新倉（總檔數與同鏈檔數上限）。"""
    if open_positions >= params["max_positions"]:
        return False
    return chain is None or chain_counts.get(chain, 0) < params["max_per_chain"]
