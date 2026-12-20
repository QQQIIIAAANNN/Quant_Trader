"""月調倉優先。各訊號只在相同樣本比較，另外列出大盤及個股方向核對。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.indexed.encode import CFG, series
from research.indexed.evaluate import metrics
from research.joint.inputs import OUT, technical
from research.joint.network import STAGES


def scores():
    rows = []
    for phase in ("validation", "test"):
        frame = pd.read_parquet(OUT / f"{phase}.parquet").dropna(subset=["up"])
        if phase == "validation":
            cut = dict(zip(CFG["folds"], [*CFG["folds"][1:], CFG["holdout"]]))
            frame = frame[frame.end < pd.to_datetime(frame.start.map(cut))]
        for (market, main, h), group in frame.groupby(["market", "is_index", "horizon"]):
            sections = {"all": group}
            if market == "TW":
                sections["institution"] = group[group.institutions]
                if not main:
                    sections["credit"] = group[group.institutions & group.credit]
            for section, part in sections.items():
                for method in ("always", "prior", *STAGES):
                    if not part.empty:
                        rows.append(dict(phase=phase, market=market, role="index" if main else "stock",
                                         horizon=h, section=section, **metrics(part, method)))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "direction.csv", index=False)
    return result


def monthly_stats():
    periods = pd.read_csv(OUT / "months.csv")
    stats = pd.read_csv(OUT / "portfolios.csv")
    matches = []
    for (market, phase), part in periods.groupby(["market", "phase"]):
        table = part[part.complete].pivot(index="entry", columns="method", values="net")
        for col in table:
            diff = table[col]-table.equal
            matches.append(dict(market=market, phase=phase, method=col, beats=int((diff>0).sum()),
                                excess=diff.mean(), positive=(table[col]>0).mean()))
    result = stats.merge(pd.DataFrame(matches), validate="one_to_one")
    result.to_csv(OUT / "performance.csv", index=False)
    return result, periods


def stability(periods):
    """以相同的完整持有期比較，另揭露重疊 12 期視窗及移除最有利兩期的敏感度。"""
    rows = []
    for (market, phase), part in periods.groupby(["market", "phase"]):
        monthly = part[part.complete].pivot(index="entry", columns="method", values="net")
        windows = (1+monthly).rolling(12).apply(np.prod, raw=True).dropna()
        for key in monthly:
            diff = monthly.rank_full - monthly[key]
            reduced = monthly.drop(diff.nlargest(2).index)
            rows.append(dict(market=market, phase=phase, comparison=key, months=len(diff),
                             average=diff.mean(), median=diff.median(), windows=len(windows),
                             win12=(windows.rank_full > windows[key]).mean(),
                             trim_full=(1+reduced.rank_full).prod()-1,
                             trim_other=(1+reduced[key]).prod()-1))
    return pd.DataFrame(rows)


def report():
    stats, periods = monthly_stats()
    checks = stability(periods)
    checks.to_csv(OUT / "stability.csv", index=False)
    accuracy = scores()
    latest = pd.read_parquet(OUT / "test.parquet")
    latest = latest[(latest.date == CFG["end"]) & (latest.horizon == CFG["primary"])]
    recent = latest[["symbol", "market", "is_index", "institutions", "credit", "full", "rank_full"]]
    indicators = []
    for market, cfg in CFG["markets"].items():
        clock = series(cfg["index"], market).index
        for symbol in [cfg["index"], *cfg["symbols"]]:
            bars = series(symbol, market).reindex(clock)
            row = technical(bars).iloc[-1].to_dict()
            indicators.append(dict(market=market, symbol=symbol, **row))
    recent = recent.merge(pd.DataFrame(indicators), on=["market", "symbol"], validate="one_to_one")
    recent.loc[recent.is_index == 1, "rank_full"] = np.nan
    recent.to_csv(OUT / "latest.csv", index=False)

    def records(f):
        return json.loads(f.to_json(orient="records", double_precision=8))

    fields = ["market", "phase", "entry", "end", "method", "net", "holdings", "complete", "skipped"]
    history = periods[periods.method.isin(["equal", "rank_full", "momentum"])][fields].copy()
    history.loc[history.method != "rank_full", "holdings"] = ""
    payload = dict(stats=records(stats), months=records(history), checks=records(checks),
                   accuracy=records(accuracy[(accuracy.phase == "test") & (accuracy.section == "all")]),
                   latest=records(recent), lock=json.loads((OUT / "lock.json").read_text(encoding="utf-8")))
    template = Path(__file__).with_name("monthly.html").read_text(encoding="utf-8")
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (OUT / "index.html").write_text(template.replace("__PAYLOAD__", data), encoding="utf-8")


if __name__ == "__main__":
    report()
