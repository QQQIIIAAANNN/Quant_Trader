"""正式 paper 帳戶。逐日原子存檔，與研究、舊帳戶隔離。"""

import json
from math import isclose, isfinite

import pandas as pd

from quant_trader.backtest.sleeve import new_account, step_day
from quant_trader.signals.prices import PRICE_TOLERANCE


def rebase(account, cfg):
    def factor(symbol, day, old):
        price = cfg["bars"][symbol].close.get(pd.Timestamp(day))
        if price is None or not isfinite(price) or price <= 0:
            raise ValueError(f"無法核對 {symbol} {day} 還原價")
        return 1.0 if isclose(price, old, rel_tol=PRICE_TOLERANCE) else float(price / old)

    for p in account["positions"].values():
        ratio = factor(p["symbol"], p["mark_date"], p["mark"])
        p["shares"] /= ratio
        for label in ("high", "stop", "mark"):
            p[label] *= ratio
    for order in account["pending"]:
        if order["side"] == "BUY":
            order["atr"] *= factor(order["symbol"], account["history"][-1]["day"], order["reference"])


def advance(path, cfg, groups, closed, start=None):
    account = new_account(cfg)
    days = cfg["calendar"]
    days = days[days <= closed]
    if path.exists():
        account = json.loads(path.read_text(encoding="utf-8"))
        days = days[days > pd.Timestamp(account["history"][-1]["day"])]
        if len(days):
            rebase(account, cfg)
    else:
        days = days[days >= start] if start is not None else days[-1:]
    for day in days:
        step_day(account, cfg, day, groups.get(day, ()), cfg.get("reviews", {}).get(day))
        path.parent.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(account, allow_nan=False, default=str), encoding="utf-8")
        temp.replace(path)
    return account
