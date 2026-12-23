"""收盤後篩選候選標的（回測引擎與盤後掃描共用）。"""

import pandas as pd

from quant_trader.models import Candidate, MarketData, Setup
from quant_trader.signals.technical import CONDITION_COLUMNS
from quant_trader.strategy.scoring import rank_candidates


def select_candidates(data: MarketData, day: pd.Timestamp, held: set[str], settings: dict) -> list[Candidate]:
    """依技術條件篩選，按相對強度與籌碼排序。"""
    filters, setups = settings["technical"]["filters"], settings["technical"]["setups"]

    columns = [CONDITION_COLUMNS[name] for name in setups]
    factors = {}
    for ticker, bars in data.bars.items():
        if ticker in held or not bars.at[day, "volume"] > 0 or pd.isna(bars.at[day, "close"]):
            continue
        if not all(bars.at[day, CONDITION_COLUMNS[name]] for name in filters):
            continue
        setup = matched_setup({column: bars.at[day, column] for column in columns}, setups)
        if setup is None or pd.isna(bars.at[day, "atr"]):  # 剛上市、ATR 未齊備時無法設停損
            continue
        news = data.sentiment.get(ticker)
        if news is not None and news.at[day, "veto"]:
            continue
        factors[ticker] = {
            "chips": float(data.chips[ticker].get(day, 0.0)) if ticker in data.chips else 0.0,
            "setup": setup,
            "atr": bars.at[day, "atr"],
        }
    if not factors:
        return []

    # 無候選的日子不用建立橫斷面，排名母體仍是當天所有有收盤價的股票。
    returns = {t: b.at[day, "rs_return"] for t, b in data.bars.items() if pd.notna(b.at[day, "close"])}
    table = pd.DataFrame.from_dict(factors, orient="index")
    table["relative_strength"] = pd.Series(returns, dtype=float).rank(pct=True)
    ranked = rank_candidates(table, settings["scoring"]["weights"])
    return [
        Candidate(
            ticker=ticker,
            market=data.market,
            setup=Setup(row["setup"]),
            score=float(row["score"]),
            atr=float(row["atr"]),
            chain=data.primary_chain.get(ticker),
        )
        for ticker, row in ranked.iterrows()
    ]


def matched_setup(row: dict | pd.Series, setups: list[str]) -> Setup | None:
    """依設定順序回傳第一個成立的型態。"""
    for name in setups:
        if row[CONDITION_COLUMNS[name]]:
            return Setup(name.upper())
    return None
