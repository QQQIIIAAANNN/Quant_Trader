"""盤後掃描：以最新收盤資料列出次日候選標的與建議部位。"""

import pandas as pd

from quant_trader.models import MarketData, Regime
from quant_trader.strategy.rules import initial_stop
from quant_trader.strategy.selection import select_candidates
from quant_trader.strategy.sizing import position_size


def scan_market(
    data: MarketData, day: pd.Timestamp, settings: dict, equity: float, held: set[str] = frozenset()
) -> pd.DataFrame:
    """以 day 收盤價估算停損與股數（實際以次日開盤價成交）。"""
    if data.regime[day] is Regime.RISK_OFF:
        return pd.DataFrame()
    rows = []
    for candidate in select_candidates(data, day, set(held), settings):
        close = float(data.bars[candidate.ticker].at[day, "close"])
        stop = initial_stop(close, candidate.atr, settings["risk"])
        rows.append(
            {
                "date": day.date(),
                "ticker": candidate.ticker,
                "setup": candidate.setup.value,
                "score": round(candidate.score, 3),
                "close": close,
                "stop": round(stop, 2),
                "shares": position_size(equity, close, stop, settings["risk"]),
                "regime": data.regime[day].value,
            }
        )
    return pd.DataFrame(rows)
