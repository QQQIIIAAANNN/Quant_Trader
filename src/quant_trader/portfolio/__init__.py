"""各市場獨立風險預算。"""

from collections import Counter


def weights(sleeves, cfg):
    groups = Counter(s[0] for s in sleeves)
    total = sum(cfg["budgets"][g] for g in groups)
    return {s: cfg["budgets"][s[0]] / groups[s[0]] / total for s in sleeves}


def limits(cfg, sleeves, macro, drawdown):
    scale = 0.5 if drawdown >= cfg["half_drawdown"] else 1.0
    budgets = {s: w * scale * macro for s, w in weights(sleeves, cfg).items()}
    return budgets, scale, drawdown >= cfg["stop_drawdown"]


def room(symbol, sleeve, sectors, cfg, budgets, equity, lots):
    """以開盤估值，包含其他策略持有的相同股票、停牌未售出的部位。"""
    sector = sectors.get(symbol)
    cap = cfg["symbol_cap"] * equity
    industry = cfg["sector_cap"] * equity
    quota = budgets[sleeve] * equity
    for p in lots:
        value = p["mark"] * p["shares"]
        if p["symbol"] == symbol:
            cap -= value
        if sectors.get(p["symbol"]) == sector:
            industry -= value
        if p["sleeve"] == sleeve:
            quota -= value
    return max(0.0, min(cap, industry, quota))
