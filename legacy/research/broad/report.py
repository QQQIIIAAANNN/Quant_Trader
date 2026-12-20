"""將已跑完的實驗彙整成可離線閱讀的雙市場研究報表。"""
import argparse
import json
from pathlib import Path

import pandas as pd

from quant_trader.config import load_profile
from research.broad.snapshot import OUT, ROOT, members
from research.trend.evaluate import OUT as TREND


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=8))


def roster(panel, sectors, through, minimum):
    """以該市場截止日為準，保留無行情與上市未滿門檻的名單。"""
    frame = panel.loc[panel.date <= pd.Timestamp(through)].sort_values("date")
    latest = frame[frame.segment == frame.groupby("symbol").segment.transform("max")]
    stats = latest.groupby("symbol").date.agg(["size", "max"])
    active = latest[latest.date == pd.Timestamp(through)].set_index("symbol")
    output = pd.Series(sectors, name="sector").to_frame().join(stats)
    output["sessions"] = output["size"].fillna(0).astype(int)
    output["usable"] = output["max"].eq(pd.Timestamp(through)) & (output.sessions >= minimum)
    output["last"] = output["max"].dt.strftime("%Y-%m-%d")
    output["price"] = active.close / active.unit_factor
    return output.drop(columns=["max", "size"]).rename_axis("ticker").reset_index()


def scan_results(daily, market, through, stocks):
    path = daily / "scan_summary.json"
    if not path.is_file():
        return None
    meta = json.loads(path.read_text(encoding="utf-8")).get(market)
    if not meta or meta["day"] != through:
        return None
    path = daily / f"scan_{market.lower()}_{through}.csv"
    if not path.is_file():
        return None
    picks = pd.read_csv(path, keep_default_na=False)
    if (len(picks) != meta["count"] or picks.ticker.duplicated().any() or not picks.date.eq(through).all()
            or not picks.ticker.isin(stocks.ticker).all() or not picks.regime.eq(meta["regime"]).all()):
        return None
    return dict(**meta, picks=records(picks[["ticker", "setup", "score"]]))


def load(folder=OUT, trend=TREND, latest=False, panels=None):
    daily = folder / "latest" if latest else folder
    payload = {}
    for name, path in [
        ("coverage", daily / "coverage.csv"), ("pools", folder / "pool_comparison.csv"),
        ("rotation", folder / "rotation.csv"), ("model", trend / "multitask/metrics.csv"),
        ("filters", trend / "fusion/summary.csv"), ("events", folder / "events.csv"),
    ]:
        payload[name] = records(pd.read_csv(path)) if path.exists() else []
    event_path = folder / "event_details.csv"
    if event_path.exists():
        keys = ["market", "mode", "status"]
        counts = pd.read_csv(event_path).groupby(keys).size().reset_index(name="n")
        payload["outcomes"] = records(counts)
    else:
        payload["outcomes"] = []
    cols = ["sector", "date", "rank", "rank_change", "members", "share", "share_lift", "hhi", "breadth",
            "rs", "buy_streak", "flow_coverage"]
    payload.update(stocks={}, scans={})
    if panels is not None:
        _, universe = load_profile("broad")
        for c in payload["coverage"]:
            m = c["market"]
            columns = ["symbol", "date", "close", "unit_factor", "segment"]
            panel = pd.read_parquet(panels / f"{m}.parquet", columns=columns)
            stocks = roster(panel, members(universe, m), c["through"], universe["minimum_sessions"])
            if len(stocks) != c["selected"] or stocks.usable.sum() != c["usable"]:
                raise ValueError(f"{m} 成分或行情已更新，請重跑 snapshot 和 rotation")
            payload["stocks"][m] = records(stocks)
            payload["scans"][m] = scan_results(daily, m, c["through"], stocks)
    for m in ("TW", "US"):
        table = pd.read_csv(daily / f"{m}_rotation.csv", usecols=cols)
        info = next((c for c in payload["coverage"] if c["market"] == m), None)
        if info and table.date.max() != info["through"]:
            raise ValueError(f"{m} 排行與行情日期不同，請重跑 rotation")
        selected = table[table.date.isin(sorted(table.date.unique())[-60:]) & table["rank"].notna()]
        payload[m] = records(selected.sort_values(["date", "rank", "sector"]))
    return payload


def render(data):
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    return template.replace("__DATA__", payload)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latest", action="store_true", help="產業排行與覆蓋率改用新快照，歷史比較保持固定")
    args = parser.parse_args()
    path = OUT / ("research_latest.html" if args.latest else "research.html")
    panels = ROOT / "latest" if args.latest else ROOT
    path.write_text(render(load(latest=args.latest, panels=panels)), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
