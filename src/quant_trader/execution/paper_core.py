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
    policy = {
        k: cfg[k]
        for k in ("portfolio", "regime", "technical", "risk", "costs", "sleeves", "paper", "sectors")
        if k in cfg
    }
    if path.exists():
        account = json.loads(path.read_text(encoding="utf-8"))
        if account["policy"] != policy:
            raise ValueError("同版本設定不同，請升版並記錄原因")
        days = days[days > pd.Timestamp(account["history"][-1]["day"])]
        if len(days):
            rebase(account, cfg)
    else:
        account["policy"] = policy
        days = days[days >= start] if start is not None else days[-1:]
    for day in days:
        step_day(account, cfg, day, groups.get(day, ()), cfg.get("reviews", {}).get(day))
        path.parent.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(account, allow_nan=False, default=str), encoding="utf-8")
        temp.replace(path)
    return account


def run_market(cfg, paper, now, directory, *, dry_run=False):
    import exchange_calendars as xc

    from quant_trader.backtest.sleeve import group_signals
    from quant_trader.execution.paper import closed_calendar
    from quant_trader.models import Market
    from quant_trader.strategy import momentum, value
    from quant_trader.strategy.candidates import publish, read_events

    market = cfg["market"]
    days = closed_calendar(cfg["calendar"], Market(market), now)
    if not len(days):
        raise ValueError(f"{market} 缺已收盤行情")
    path = directory / f"v{paper['version']}" / f"{market}.json"
    last = None
    if path.exists():
        last = pd.Timestamp(json.loads(path.read_text(encoding="utf-8"))["history"][-1]["day"])
        if last not in days:
            raise ValueError(f"{market} 缺上次處理日 {last}")
    due = days[days > last] if last is not None else days[-1:]
    if not len(due):
        print(market, "無新增收盤日", last.date())
        return
    active = paper["sleeves"][market]
    if not dry_run:
        from quant_trader.config import resolve_path

        for name in active:
            if name.startswith("E"):
                missing = [
                    d
                    for d in due
                    if not resolve_path(f"data/candidates/{name}/{market}_{d.date()}.parquet").is_file()
                ]
                if missing:
                    print(f"{market} {name} 缺 {len(missing)} 日候選，該策略未使用額度留現金")
    exchange = xc.get_calendar("XTAI" if market == "TW" else "XNYS")
    following = exchange.date_to_session(days[-1] + pd.Timedelta(days=1), direction="next")
    closed = dict(cfg, calendar=days, bars={s: b.loc[: days[-1]] for s, b in cfg["bars"].items()})
    frames = {"M": momentum.candidates(closed, paper["momentum"], following)}
    if "V" in active or set(value.review_days(days)).intersection(due):
        frames["V"] = value.candidates(value.evaluate(closed))
    else:
        frames["V"] = frames["M"].iloc[:0]
    if not dry_run:
        for sleeve, frame in frames.items():
            publish(frame, market, sleeve, due)
    for name in active:
        if name.startswith("E"):
            frames[name] = read_events(market, name, due[0], due[-1])
    enabled = [f for name, f in frames.items() if name in active and not f.empty]
    live = pd.concat(enabled, ignore_index=True) if enabled else frames["M"].iloc[:0]
    groups = group_signals(live.loc[live.date.isin(due)], cfg)
    account = advance(path, dict(cfg, sleeves=active, paper=paper), groups, days[-1])
    print(
        market, account["history"][-1], "持倉", len(account["positions"]), "待成交", len(account["pending"])
    )
    return account


def main():
    import argparse
    from datetime import datetime, timezone
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from quant_trader.backtest.core import load_core
    from quant_trader.config import CONFIG_DIR, load_yaml, resolve_path

    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="獨立空帳戶驗證，不寫正式帳戶及候選")
    args = parser.parse_args()
    paper = load_yaml(CONFIG_DIR / "settings_paper.yaml")
    if not args.check and paper["version"] < 1:
        raise ValueError("草稿不得啟動")
    if paper["review"]:
        raise ValueError("此版本未核准 LLM 下單")
    now = datetime.now(timezone.utc)
    with TemporaryDirectory() as temp:
        directory = Path(temp) if args.check else resolve_path("data/paper/core")
        for cfg in load_core(now.date(), snapshot=False):
            run_market(cfg, paper, now, directory, dry_run=args.check)


if __name__ == "__main__":
    main()
