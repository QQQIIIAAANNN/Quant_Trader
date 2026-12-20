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
    shared = cfg.get("shared_budget", False)
    quota = (sum(budgets.values()) if shared else budgets[sleeve]) * equity
    for p in lots:
        value = p["mark"] * p["shares"]
        if p["symbol"] == symbol:
            cap -= value
        if sectors.get(p["symbol"]) == sector:
            industry -= value
        if shared or p["sleeve"] == sleeve:
            quota -= value
    return max(0.0, min(cap, industry, quota))


def read_reviews(market, days, cutoff, root=None):
    """只接受訓練截止日以後且原因一致的減碼或否決，缺檔視為 keep。"""
    import logging

    import pandas as pd

    from quant_trader.config import resolve_path

    result = {}
    if not cutoff:
        return result
    for day in days[days > pd.Timestamp(cutoff)]:
        path = (root or resolve_path("data/review")) / f"{market}_{day.date()}.parquet"
        if not path.exists():
            continue
        try:
            rows = pd.read_parquet(path)
            unique = rows.drop_duplicates(["sleeve", "symbol"], keep=False)
            valid = unique[unique.confidence.between(0, 1)]
            result[day] = {
                f"{r.sleeve}/{r.symbol}": r.verdict
                for r in valid.itertuples()
                if (r.verdict, r.reason_code) in {("reduce", "adverse"), ("veto", "invalidated")}
            }
        except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
            logging.warning("複核資料略過 %s %s", path, exc)
    return result
