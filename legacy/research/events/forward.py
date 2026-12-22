"""E4 確定性研究及截止日後逐月影子評估。"""

import json
import re

import pandas as pd

from quant_trader.config import resolve_path
from quant_trader.data.events import connect, local, universe
from quant_trader.strategy.event import ZONES
from research.events.study import evaluate, net, prices_for, study

KEYS = [
    "market",
    "mode",
    "task",
    "event_type",
    "judgment",
    "model",
    "version",
    "quantization",
    "prompt_version",
    "cutoff",
]
COLUMNS = [
    "month",
    *KEYS,
    "count",
    "mean_net",
    "positive_fraction",
    "distinct_events",
    "months",
    "sample_ready",
]


def codes(rows):
    for row in rows.itertuples():
        fields = json.loads(row.fields)
        if row.source == "SEC":
            values = re.findall(r"\b\d{1,2}\.\d{2}\b", fields.get("items") or "")
        elif row.source in ("上市重訊", "上櫃重訊"):
            values = re.findall(r"\d+(?:-\d+)?", fields.get("符合條款") or "")
        else:
            continue
        for value in sorted(set(values)):
            for days in (5, 20, 60):
                yield dict(
                    symbol=row.symbol,
                    rule="E4_" + value,
                    stamp=local(row.published_at),
                    source_id=row.event_id,
                    season="all",
                    days=days,
                )


def observations(db, raw):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='inference'").fetchone():
        return
    by_id = {key: group for key, group in raw.groupby("event_id")}
    for (
        task,
        subject,
        meta,
        output,
        finished,
    ) in (
        db.execute("""SELECT task,subject,meta,output,finished
            FROM inference WHERE output IS NOT NULL AND task IN ('extract','review')""")
    ):
        key, attrs, answer = map(json.loads, (subject, meta, output))
        cutoff = pd.Timestamp(attrs["cutoff"]).date()
        if task == "review":
            if pd.Timestamp(key["date"]).date() <= cutoff:
                continue
            yield dict(
                **attrs,
                market=key["market"],
                symbol=key["symbol"],
                task=task,
                mode="replay" if "replay_at" in key else "forward",
                stamp=local(key.get("replay_at", finished)),
                event_type=key["sleeve"],
                judgment=answer["verdict"],
                identity=subject,
            )
        elif key in by_id:
            for row in by_id[key].itertuples():
                stamp = local(row.published_at)
                if stamp.tz_convert(ZONES[row.market]).date() <= cutoff:
                    continue
                for mode, t in [
                    ("replay", stamp),
                    ("forward", max(stamp, local(row.first_seen_at), local(finished))),
                ]:
                    if mode == "forward" and t - stamp > pd.Timedelta(hours=72):
                        continue
                    yield dict(
                        **attrs,
                        market=row.market,
                        symbol=row.symbol,
                        task=task,
                        mode=mode,
                        stamp=t,
                        event_type=answer["type"],
                        judgment=answer["direction"],
                        identity=key,
                    )


def monthly(items, prices, as_of):
    samples = []
    for item in items:
        m = item["market"]
        p = prices[m].get(item["symbol"])
        if p is None:
            continue
        day = item["stamp"].tz_convert(ZONES[m]).tz_localize(None).normalize()
        i = p.index.searchsorted(day, side="right")
        j = i + 19
        if j >= len(p) or p.index[j].date() >= as_of.tz_convert(ZONES[m]).date():
            continue
        entry, exit = p.open.iloc[i], p.close.iloc[j]
        if entry > 0 and exit > 0:
            samples.append(
                dict(
                    item, month=p.index[j].strftime("%Y-%m"), value=net(m, entry, exit)
                )
            )
    if not samples:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame(samples).dropna(subset=["value"])
    df["positive"] = df.value > 0
    summaries = []
    for _, group in df.groupby(KEYS):
        for month, part in group.groupby("month"):
            history = group[group.month <= month]
            count = history.identity.nunique()
            stamps = history.stamp
            ready = (
                count >= 20 and stamps.min() + pd.DateOffset(months=6) <= stamps.max()
            )
            summaries.append(
                dict(
                    part.iloc[0][KEYS],
                    month=month,
                    count=len(part),
                    mean_net=part.value.mean(),
                    positive_fraction=part.positive.mean(),
                    distinct_events=count,
                    months=history.month.nunique(),
                    sample_ready=ready,
                )
            )
    return pd.DataFrame(summaries, columns=COLUMNS)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--month-end",
        action="store_true",
        help="僅月底或次月初更新影子月報，不選參、不發布",
    )
    month_end = parser.parse_args().month_end
    now = pd.Timestamp.now("Asia/Taipei")
    if month_end and not (now.is_month_end or now.day == 1):
        return
    folder = resolve_path("reports/events")
    folder.mkdir(parents=True, exist_ok=True)
    db = connect()
    raw = pd.read_sql_query("SELECT * FROM observed", db)
    prices = {m: prices_for(m) for m in ZONES}
    for market in () if month_end else ZONES:
        pool = universe()[market]
        frame = raw[(raw.market == market) & raw.symbol.isin(pool)]
        rows = list(codes(frame))
        print(market, "代碼事件", len(rows) // 3, "行情", len(prices[market]))
        if len(prices[market]) != len(pool):
            continue
        table = study(rows, prices[market], market)
        if not table.empty:
            table.to_csv(folder / f"{market}_E4.csv", index=False)
            from quant_trader.backtest.core import load_core

            cfg = next(c for c in load_core() if c["market"] == market)
            evaluate(rows, table, cfg, folder)
    result = monthly(observations(db, raw), prices, pd.Timestamp.now("UTC"))
    path = folder / "forward.csv"
    if path.exists():
        previous = pd.read_csv(path)
        if not previous.empty:
            result = pd.concat([previous, result], ignore_index=True).drop_duplicates(
                ["month", *KEYS], keep="last"
            )
    temp = path.with_suffix(".tmp")
    result.to_csv(temp, index=False)
    temp.replace(path)
    print("已實現分組", len(result))


if __name__ == "__main__":
    main()
