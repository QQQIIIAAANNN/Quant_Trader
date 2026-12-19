"""發布後反應與判讀後可觀察的報酬分列，兩者皆不匯入交易評分。"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_trader.config import CONFIG_DIR, load_yaml, resolve_path
from quant_trader.models import Market
from quant_trader.monitor.language import QUESTIONS
from research.broad.snapshot import CFG, OUT, ROOT
from research.kronos.chart import calendar

INDUSTRIES = load_yaml(CONFIG_DIR / "monitor.yaml")["event_industries"]


def timestamp(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("事件時間缺時區或缺值")
    return stamp.tz_convert("UTC")


def next_open(cal, stamp):
    day = cal.date_to_session(stamp.tz_convert(cal.tz).date(), direction="next")
    return day if cal.session_open(day) > stamp else cal.next_session(day)


def timing(row, cal):
    published = timestamp(row["published"])
    available = max(timestamp(row[key]) for key in ("published", "seen", "reviewed"))
    if row.get("evidence_seen"):
        available = max(available, timestamp(row["evidence_seen"]))
    first = next_open(cal, published)
    expiry = cal.session_offset(first, row["ttl_sessions"] - 1)
    return first, next_open(cal, available), expiry


def outcomes(bars, sectors, minimum):
    eligible = bars.sector.isin(sectors) if sectors else pd.Series(True, index=bars.index)
    def average(group):
        values = group["return"].dropna()
        valid = len(values) > 0 and len(values) >= minimum * len(group)
        return (values.mean() if valid else np.nan), len(values)

    target, count = average(bars.loc[eligible])
    benchmark, _ = average(bars)
    if pd.isna(target) or pd.isna(benchmark):
        return dict(status="missing", constituents=count)
    return dict(status="settled", constituents=count, actual=target, benchmark=benchmark,
                excess=target-benchmark)


def study(events, panel, market, now):
    cal = calendar(market)
    opens = panel.pivot(index="date", columns="symbol", values="open")
    closes = panel.pivot(index="date", columns="symbol", values="close")
    segments = panel.pivot(index="date", columns="symbol", values="segment") if "segment" in panel else None
    groups = panel.drop_duplicates("symbol").set_index("symbol").sector
    records = []
    for event in events:
        if (event.get("status") == "待核實" or event.get("industry") not in INDUSTRIES
                or any(event.get(k) not in choices.values() for k, choices in QUESTIONS.items())):
            continue
        published, reviewed, expiry = timing(event, cal)
        if max(timestamp(event[k]) for k in ("published", "seen", "reviewed", "evidence_seen") if event.get(k)) > now:
            continue
        for mode, entry in [("retrospective", published), ("forward", reviewed)]:
            row = {k: event.get(k) for k in ("title", "source", "published", "seen", "reviewed", "evidence_seen",
                                               "industry", "ttl_sessions", "importance", "direction")}
            row.update(market=market.value, mode=mode, entry=entry, expiry=expiry)
            records.append(row)
            if entry > expiry:
                row.update(status="expired")
                continue
            if cal.session_close(expiry) + pd.Timedelta(minutes=30) > now:
                row.update(status="pending")
                continue
            previous = cal.previous_session(entry)
            if previous not in closes.index or entry not in opens.index or expiry not in closes.index:
                row.update(status="missing")
                continue
            first = opens.loc[entry]
            ret = closes.loc[expiry] / first.where(first > 0) - 1
            if segments is not None:
                ret = ret.where(segments.loc[previous] == segments.loc[expiry])
            bars = groups.to_frame().join(ret.rename("return")).loc[closes.loc[previous].dropna().index]
            sectors = INDUSTRIES[event["industry"]][market.value]
            row.update(outcomes(bars, sectors, CFG["rotation"]["min_quote_coverage"]))
    return pd.DataFrame(records)


def summary(detail):
    if detail.empty or not detail.status.eq("settled").any():
        return pd.DataFrame(columns=["market", "mode", "importance", "n"])
    done = detail[detail.status == "settled"].copy()
    # 同日、同方向和同一組合的重複報導只計一次。
    keys = ["market", "mode", "entry", "expiry", "industry", "importance", "direction"]
    paired = done.drop_duplicates(keys)
    scored = paired.assign(hit=(paired.direction * paired.actual > 0).where(paired.direction != 0))
    return scored.groupby(["market", "mode", "importance"], as_index=False).agg(
        n=("entry", "size"), days=("entry", "nunique"), actual=("actual", "mean"),
        excess=("excess", "mean"), directional=("hit", "count"), hit=("hit", "mean"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    path = resolve_path("data/monitor/events.json")
    events = json.loads(path.read_text(encoding="utf-8"))
    now = pd.Timestamp.now(tz="UTC")
    detail = pd.concat([study(events, pd.read_parquet(args.panel_dir / f"{m.value}.parquet"), m, now)
                        for m in Market], ignore_index=True)
    if detail.empty:
        raise SystemExit("沒有完整判讀，請先用 monitor --model-dir 收集事件")
    OUT.mkdir(parents=True, exist_ok=True)
    detail.to_csv(OUT / "event_details.csv", index=False)
    report = summary(detail)
    report.to_csv(OUT / "events.csv", index=False)
    print(detail.groupby(["market", "mode", "status"]).size())
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
