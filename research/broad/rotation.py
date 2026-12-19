"""以本地收盤資料排名。先固定名次，再對齊未來成交報酬。"""
import argparse

import numpy as np
import pandas as pd

from quant_trader.signals.prices import above
from research.broad.snapshot import CFG, END, OUT, ROOT

SPEC = CFG["rotation"]


def sector_panel(frame, calendar, spec=SPEC):
    """整個市場共用交易日。缺成交量或缺法人紀錄會中斷連買。"""
    def wide(column):
        return frame.pivot(index="date", columns="symbol", values=column).reindex(calendar)

    traded = wide("volume") > 0
    close = wide("close").where(traded)
    first = wide("open").where(traded).shift(-1)
    amount = wide("amount").where(traded)
    total = amount.sum(axis=1, min_count=1)
    weights = amount.div(total.where(total > 0), axis=0)
    segment = wide("segment") if "segment" in frame else close * 0
    prior = close.shift().where(segment == segment.shift())
    advanced = above(close, prior).where(close.notna() & prior.notna()).astype(float)
    n = spec["window"]
    momentum = close.pct_change(n, fill_method=None).where(segment == segment.shift(n))
    stats = pd.DataFrame(dict(
        members=close.count(axis=1), amount=total, hhi=weights.pow(2).sum(axis=1, min_count=1),
        breadth=advanced.mean(axis=1), momentum=momentum.mean(axis=1),
        momentum_n=momentum.count(axis=1), breadth_n=advanced.count(axis=1),
    ))
    stats["flow_coverage"] = stats["buy_streak"] = np.nan
    if "net" in frame:
        recent = wide("net").where(traded).rolling(spec["streak"]).min().shift()
        streak = (recent > 0).where(recent.notna() & close.notna()).astype(float)
        streak = streak.where(segment == segment.shift(spec["streak"]))
        stats["flow_coverage"] = streak.count(axis=1) / stats.members.replace(0, np.nan)
        stats["buy_streak"] = streak.mean(axis=1).where(stats.flow_coverage >= spec["min_flow_coverage"])
    for h in spec["horizons"]:
        gross = (close.shift(-h) / first.where(first > 0) - 1).where(close.notna())
        gross = gross.where(segment == segment.shift(-h))
        stats[f"count_{h}"] = gross.count(axis=1)
        stats[f"return_{h}"] = gross.mean(axis=1).where(
            stats[f"count_{h}"] >= stats.members * spec["min_quote_coverage"])
    return stats.rename_axis("date").reset_index()


def rank_sectors(table, spec=SPEC):
    t = table.sort_values(["sector", "date"]).copy()
    by_day = t.groupby("date")
    t["share"] = t.amount / by_day.amount.transform("sum").replace(0, np.nan)
    prior = t.groupby("sector").share.transform(lambda s: s.shift().rolling(spec["window"]).mean())
    t["share_lift"] = t.share / prior.where(prior > 0) - 1
    denominator = by_day.momentum_n.transform("sum").replace(0, np.nan)
    t["rs"] = t.momentum - (t.momentum * t.momentum_n).groupby(t.date).transform("sum") / denominator
    good = ((t.members >= spec["min_members"]) &
            (t[["breadth_n", "momentum_n"]].min(axis=1) >= t.members * spec["min_quote_coverage"]))
    signals = ["share_lift", "breadth", "rs", "hhi", "buy_streak"]
    ranked = t[signals].where(good, axis=0).groupby(t.date).rank(pct=True)
    t["rotation"] = (ranked.share_lift + ranked.breadth + ranked.rs + 1 - ranked.hhi) / 4
    t["with_flows"] = (4 * t.rotation + ranked.buy_streak) / 5
    t["rank"] = t.groupby("date").rotation.rank(ascending=False, method="min")
    t["rank_change"] = t.groupby("sector")["rank"].shift() - t["rank"]
    return t.sort_values(["date", "rank", "sector"])


def study(table, spec=SPEC):
    rows = []
    calendar = pd.Index(sorted(table.date.unique()))
    signals = ["share", "share_lift", "breadth", "hhi", "rs", "rotation", "buy_streak", "with_flows"]
    for signal in signals + ["rotation_same_flow_sample"]:
        key = "rotation" if signal == "rotation_same_flow_sample" else signal
        eligible = table[table.rotation.notna() & table[key].notna()].copy()
        if signal == "rotation_same_flow_sample":
            eligible = eligible[eligible.with_flows.notna()]
        # 選股時不能先剔除未來停牌或缺價的產業。
        eligible = eligible.sort_values(["date", "sector"])
        positions = eligible.groupby("date")[key].rank(method="first", ascending=False)
        for h in spec["horizons"]:
            outcome = eligible[f"return_{h}"]
            days = eligible.date
            all_ret = outcome.groupby(days).mean()
            leaders = outcome.where(positions <= spec["top"]).groupby(days)
            complete = (outcome.groupby(days).count() == days.groupby(days).size()) & (
                days.groupby(days).size() > spec["top"])
            if not complete.any():
                continue
            spread = (leaders.mean() - all_ret)[complete]
            # 依起算日錯開成 h 組，各組內的持有期互不重疊。
            offsets = spread.groupby(calendar.get_indexer(spread.index) % h).mean()
            ranks = eligible[[key, f"return_{h}"]].groupby(days).rank()
            diff = ranks - ranks.groupby(days).transform("mean")
            denom = diff.pow(2).groupby(days).sum().prod(axis=1).pow(.5)
            ic = diff.prod(axis=1).groupby(days).sum() / denom.where(denom > 0)
            rows.append(dict(signal=signal, horizon=h, dates=len(spread), ic_dates=ic[complete].count(),
                             rank_ic=ic[complete].mean(), offsets=len(offsets),
                             positive_offsets=int((offsets > 0).sum()), worst_offset=offsets.min(),
                             best_offset=offsets.max(), top=leaders.mean()[complete].mean(),
                             all_sectors=all_ret[complete].mean(), spread=spread.mean(), positive=(spread > 0).mean()))
    return pd.DataFrame(rows)


def sessions(panel, minimum):
    # 固定當日報價家數門檻，避免以未來的市場家數判斷當天是否有效。
    counts = panel.groupby("date").size()
    return counts[counts >= minimum].index


def analyze(panel, spec=SPEC):
    calendar = sessions(panel, spec["min_session_names"])
    frames = [sector_panel(group, calendar, spec).assign(sector=name)
              for name, group in panel.groupby("sector")]
    return rank_sectors(pd.concat(frames, ignore_index=True), spec)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latest", action="store_true")
    latest = parser.parse_args().latest
    folder, output = (ROOT / "latest", OUT / "latest") if latest else (ROOT, OUT)
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for market in ["TW", "US"]:
        panel = pd.read_parquet(folder / f"{market}.parquet")
        history = analyze(panel if latest else panel.loc[panel.date <= END])
        history.to_csv(output / f"{market}_rotation.csv", index=False)
        reports.append(study(history).assign(market=market))
    result = pd.concat(reports)
    result.to_csv(output / "rotation.csv", index=False)
    print(result[result.horizon == 5].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
