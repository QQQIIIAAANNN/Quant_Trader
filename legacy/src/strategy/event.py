"""只產生事件訊號。績效未驗收時禁止輸出交易候選。"""

import pandas as pd
from quant_trader.strategy.candidates import publish

COLUMNS = "date market symbol sleeve action conviction horizon_days thesis invalidation source_ids as_of".split()
ZONES = {"TW": "Asia/Taipei", "US": "America/New_York"}
CLOSE = {"TW": (13, 30), "US": (16, 0)}
INVALID = {
    "E1": "rev_yoy_neg",
    "E2": "sue_nonpositive",
    "E3": "dividend_cancelled",
    "E4": "disclosure_reversed",
}


def signal(row, rule, horizons, stamp=None):
    for days in horizons:
        yield dict(
            symbol=row.symbol,
            rule=rule,
            days=days,
            stamp=stamp if stamp is not None else row.available_at,
            source_id=row.source_id,
            season="all",
        )


def revenue(frame, *, exits=False):
    history = {}
    for r in frame.sort_values("available_at").itertuples():
        p = r.period.to_period("M")
        if p in history:
            continue
        history[p] = r.revenue

        def yoy(i, p=p):
            base = history.get(p - i - 12)
            return history[p - i] / base - 1 if base and p - i in history else None

        current = yoy(0)
        prior = [yoy(i) for i in (1, 2, 3)]
        if exits:
            if current is not None and current < 0:
                yield from signal(r, "E1_reverse", [1])
            continue
        if current is not None:
            if None not in prior and current > sum(prior) / 3:
                yield from signal(r, "E1_accel", [5, 20, 60])
            if prior[0] is not None and prior[0] <= 0 < current:
                yield from signal(r, "E1_positive", [5, 20, 60])
        previous = [v for k, v in history.items() if k < p]
        if len(previous) >= 12 and r.revenue > max(previous):
            yield from signal(r, "E1_high", [5, 20, 60])


def earnings(frame, market, *, exits=False):
    eps = {}
    for r in frame.sort_values("available_at").itertuples():
        if market == "US" and not getattr(r, "split_verified", False):
            continue
        value = getattr(r, "EPS" if market == "TW" else "eps_diluted", None)
        if pd.isna(value):
            continue
        q = r.period.to_period("Q")
        amended = q in eps
        eps[q] = value
        if amended or q - 4 not in eps:
            continue
        prior = [
            eps[q - i] - eps[q - i - 4]
            for i in range(1, 9)
            if q - i in eps and q - i - 4 in eps
        ]
        if len(prior) < 4:
            continue
        scale = pd.Series(prior).std()
        if exits:
            if scale > 0 and value <= eps[q - 4]:
                yield from signal(r, "E2_reverse", [1])
            continue
        if scale > 0 and (value - eps[q - 4]) / scale >= 1:
            yield from signal(r, "E2_sue", [20, 40, 60])


def closing(day, market):
    h, m = CLOSE[market]
    return pd.Timestamp(day).normalize().tz_localize(ZONES[market]) + pd.Timedelta(
        hours=h, minutes=m
    )


def dividends(frame, prices):
    calendar = prices.index
    for r in frame.itertuples():
        ex = calendar.get_indexer([r.period])[0]
        if ex < 1:
            continue
        season = "JulAug" if r.period.month in (7, 8) else "other"
        announced = getattr(r, "announced_at", None)
        if pd.notna(announced):
            for n in (5, 10, 20):
                when = pd.Timestamp(announced)
                if when.tzinfo is None:
                    when = when.tz_localize(ZONES["TW"])
                if ex > n and when <= closing(calendar[ex - n - 1], "TW"):
                    yield dict(
                        symbol=r.symbol,
                        rule="E3_pre",
                        stamp=closing(calendar[ex - n - 1], "TW"),
                        source_id=r.source_id,
                        days=n,
                        season=season,
                    )
        if "raw_close" not in prices:
            continue
        target = prices.raw_close.iloc[ex - 1]
        after = prices.raw_close.iloc[ex : ex + 20]
        hits = after[after >= target]
        if not hits.empty:
            stamp = max(closing(hits.index[0], "TW"), r.available_at)
            for s in signal(r, "E3_fill", [5, 20, 60], stamp):
                yield dict(s, season=season)


def qualifies(ins, out):
    return out["sharpe"] >= 0.7 * ins["sharpe"] and out["cagr"] > 0


def candidates(rows, market, calendar):
    output = []
    for r in rows:
        sleeve = r["rule"][:2]
        stamp = r["stamp"].tz_convert(ZONES[market])
        day = stamp.tz_localize(None).normalize()
        idx = calendar.searchsorted(day, side="right") - 1
        if idx < 0 or idx + 1 >= len(calendar):
            continue
        output.append(
            [
                calendar[idx],
                market,
                r["symbol"],
                sleeve,
                r.get("action", "enter"),
                1.0,
                r["days"],
                r["rule"],
                INVALID[sleeve],
                [r["source_id"]],
                stamp,
            ]
        )
    return pd.DataFrame(output, columns=COLUMNS).drop_duplicates(
        ["date", "sleeve", "symbol"]
    )


def reversals(market, symbols, rule, horizon, end):
    from quant_trader.data.fundamentals import load

    if rule[:2] not in {"E1", "E2"}:
        return
    for symbol in symbols:
        history = load(market, [symbol], end)
        if rule.startswith("E1"):
            rows = revenue(history[history.kind == "MonthRevenue"], exits=True)
        else:
            rows = earnings(
                history[history.kind.isin(["SEC", "FinancialStatements"])],
                market,
                exits=True,
            )
        for row in rows:
            yield dict(row, action="exit", days=horizon, rule=rule)


def write_candidates(frame, ins, out, calendar):
    if frame.empty or not qualifies(ins, out):
        return
    publish(frame, frame.market.iloc[0], frame.sleeve.iloc[0], calendar)
