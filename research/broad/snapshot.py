"""獨立批次行情。保留市場日期，不把第三方批次資料寫進舊版回測快取。"""
import argparse
import hashlib
import json
import re
from io import BytesIO
from zipfile import ZipFile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from quant_trader.config import load_profile, resolve_path
from research.broad.universe import CFG
from research.trend.fundamentals import END

ROOT = resolve_path("data/broad")
US = ROOT / "us/data/US"
OUT = resolve_path("reports/broad")
SOURCES = CFG["sources"]
KEYS = ["symbol", "date"]
OHLC = ["open", "high", "low", "close"]


def latest_sources(tw, us):
    tag = tw["tag_name"]
    if not re.fullmatch(r"data-daily-\d{4}-\d{2}-\d{2}", tag):
        raise ValueError("無法識別台股批次版本")
    archive, = [a for a in tw["assets"] if re.fullmatch(r"nanachi-tw-daily-[0-9_-]+to_[0-9-]+\.zip", a["name"])]
    files = {s["rfilename"]: s for s in us["siblings"]}
    hashes = {name: files[f"data/US/{name}.parquet"]["lfs"]["sha256"] for name in SOURCES["us_sha256"]}
    digest = archive["digest"].removeprefix("sha256:")
    if not re.fullmatch("[0-9a-f]{40}", us["sha"]) or not all(
            re.fullmatch("[0-9a-f]{64}", h) for h in [digest, *hashes.values()]):
        raise ValueError("批次資料版本或雜湊缺漏")
    return dict(tw_release=tag + "/" + archive["name"], tw_sha256=digest, us_revision=us["sha"], us_sha256=hashes)


def discover():
    def query(url):
        response = requests.get(url, timeout=(10, 60))
        response.raise_for_status()
        return response.json()

    return latest_sources(
        query("https://api.github.com/repos/nanachi1212/TWstockfor_tick-stock-panel/releases/latest"),
        query("https://huggingface.co/api/datasets/defeatbeta/yahoo-finance-data?blobs=true"))


def digest_of(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ensure_file(url, path, sha256, refresh=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if digest_of(path) == sha256:
            return
        if not refresh:
            raise ValueError(f"{path.name} 與固定快照不符")
    src = path.with_suffix(".part")
    with requests.get(url, stream=True, timeout=(10, 120)) as response:
        response.raise_for_status()
        with src.open("wb") as out:
            for block in response.iter_content(1024 * 1024):
                out.write(block)
    if digest_of(src) != sha256:
        raise ValueError(f"{src.name} 版本或內容不符，未使用")
    src.replace(path)


def download(sources, directory):
    refresh = directory != ROOT
    tw = "https://github.com/nanachi1212/TWstockfor_tick-stock-panel/releases/download/"
    ensure_file(tw + sources["tw_release"], directory / "tw.zip", sources["tw_sha256"], refresh)
    prefix = "https://huggingface.co/datasets/defeatbeta/yahoo-finance-data/resolve/"
    for name, digest in sources["us_sha256"].items():
        url = f"{prefix}{sources['us_revision']}/data/US/{name}.parquet"
        ensure_file(url, directory / "us/data/US" / (name + ".parquet"), digest, refresh)


def members(universe, market):
    field = "leaders" if market == "US" else "tw_followers"
    return {s: c["name"] for c in universe["chains"].values() for s in c[field]}


def tw_symbols(series):
    return series.str.replace(".TWSE", ".TW", regex=False).str.replace(".TPEX", ".TWO", regex=False)


def taiwan(directory):
    with ZipFile(directory / "tw.zip") as archive:
        def read(name, fields):
            return pd.read_parquet(BytesIO(archive.read(name)), columns=fields)

        def parts(kind, fields):
            rows = [read(path, KEYS + fields) for path in archive.namelist()
                    if path.startswith(f"data/taiwan/{kind}/date=") and path.endswith("/part.parquet")]
            return pd.concat(rows, ignore_index=True)

        bars = parts("daily", OHLC + ["volume", "amount"])
        flows = parts("institutional", ["official_net", "has_discrepancy"])
        actions = read("data/taiwan/adj_factor/events.parquet", ["symbol", "effective_date", "factor", "status"])
    actions = actions.loc[actions.status.eq("verified") & (actions.factor > 0)].rename(columns={"effective_date": "date"})
    actions = actions.groupby(KEYS, as_index=False).factor.prod()
    flows["net"] = flows.official_net.where(flows.has_discrepancy.eq(False))
    bars = bars.merge(flows[KEYS + ["net"]], how="left", validate="one_to_one")
    bars = bars.merge(actions, how="left", on=KEYS, validate="one_to_one")
    bars["symbol"] = tw_symbols(bars.symbol)
    bars["multiplier"] = 1 / bars.factor.fillna(1.)
    return bars


def america(symbols, directory, start=CFG["start"]):
    folder = directory / "us/data/US"
    fields = [("symbol", pa.string()), ("report_date", pa.string())]
    schema = pa.schema(fields + [(c, pa.float64()) for c in OHLC + ["volume"]])
    table = pq.read_table(folder / "stock_prices.parquet", schema=schema,
                          filters=[("report_date", ">=", start), ("symbol", "in", list(symbols))])
    bars = table.to_pandas()
    dividends = pd.read_parquet(folder / "stock_dividend_events.parquet")
    dividends["cash"] = dividends.amount.astype(float)
    cash = dividends.groupby(["symbol", "report_date"], as_index=False).cash.sum()
    bars = bars.merge(cash, how="left", validate="one_to_one").rename(columns={"report_date": "date"})
    bars["amount"] = bars.close * bars.volume
    # 報價已反映拆股。現金股息於除息日收盤再投資。
    bars["multiplier"] = 1 + bars.cash.fillna(0.) / bars.close.where(bars.close > 0)
    return bars


def mark_breaks(panel, market):
    grouped = panel.groupby("symbol")
    gap = grouped.date.diff().dt.days
    ratio = panel.open / grouped.close.shift()
    low, high = CFG["breaks"][market]
    change = (ratio < low) | (ratio > high) | (gap >= CFG["breaks"]["gap_days"])
    panel["segment"] = change.groupby(panel.symbol).cumsum().astype("int16")
    return panel.loc[change, KEYS].assign(market=market, gap_days=gap, open_ratio=ratio)


def prepare(bars, sectors):
    bars = bars[bars.symbol.isin(sectors)].copy()
    bars["date"] = pd.to_datetime(bars.date)
    bars = bars[bars.date >= CFG["start"]].sort_values(KEYS)
    if bars.duplicated(KEYS).any():
        raise ValueError("重複行情")
    bars["sector"] = bars.symbol.map(sectors)
    factor = bars.groupby("symbol").multiplier.cumprod()
    bars["unit_factor"] = factor
    bars[OHLC] = bars[OHLC].mul(factor, axis=0)
    valid = ((bars.volume > 0) & bars[OHLC].gt(0).all(axis=1)
             & (bars.high >= bars[["open", "close"]].max(axis=1))
             & (bars.low <= bars[["open", "close"]].min(axis=1)))
    return bars.loc[valid, KEYS + ["sector", *OHLC, "volume", "amount", "unit_factor"] + (["net"] if "net" in bars else [])]


def audit(panel, market, meta, end=END, minimum=CFG["minimum_sessions"]):
    history = panel[panel.date <= end]
    if "segment" in history:
        history = history[history.segment.eq(history.groupby("symbol").segment.transform("max"))]
    counts = history.groupby("symbol").date.agg(["size", "max"])
    usable = (counts["size"] >= minimum) & counts["max"].eq(pd.Timestamp(end))
    return dict(market=market, through=end, listed=meta["listed"], selected=meta["selected"], quotes=len(counts),
                usable=int(usable.sum()), pool_coverage=meta["selected"]/meta["listed"],
                usable_coverage=usable.sum()/meta["listed"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latest", action="store_true", help="另存最新快照供觀察到期事件")
    latest = parser.parse_args().latest
    sources = discover() if latest else SOURCES
    folder, output = (ROOT / "latest", OUT / "latest") if latest else (ROOT, OUT)
    raw = ROOT if sources == SOURCES else folder
    download(sources, raw)
    _, universe = load_profile("broad")
    folder.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    counts, breaks = [], []
    for m in ["TW", "US"]:
        sectors = members(universe, m)
        panel = prepare(taiwan(raw) if m == "TW" else america(sectors, raw), sectors)
        breaks.append(mark_breaks(panel, m))
        end = panel.date.max().date().isoformat() if latest else END
        counts.append(audit(panel, m, universe["coverage"][m], end, universe["minimum_sessions"]))
        panel.to_parquet(folder / f"{m}.tmp", index=False)
    table = pd.DataFrame(counts)
    print(table.to_string(index=False))
    if (table.usable_coverage < .5).any():
        raise SystemExit("至少一個市場行情覆蓋率未達五成，舊快照未變更")
    for m in ("TW", "US"):
        (folder / f"{m}.tmp").replace(folder / f"{m}.parquet")
    (folder / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    pd.concat(breaks).to_csv(output / "discontinuities.csv", index=False)
    table.to_csv(output / "coverage.csv", index=False)


if __name__ == "__main__":
    main()
