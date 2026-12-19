"""獨立研究池的日 K 及總經快照。核心標的仍沿用專案行情快取。"""
import logging
from copy import deepcopy
from datetime import date
from io import StringIO

import pandas as pd
import requests

from quant_trader.config import market_of, resolve_path, tradable_tickers
from quant_trader.data.macro import FRED_CSV_URL, parse_fred_csv
from quant_trader.data.market import COLUMNS, fetch_many
from quant_trader.data.store import cached
from quant_trader.models import Market

log = logging.getLogger(__name__)


def scan_settings(settings, latest):
    """切換掃描資料，不動回測快照、基準幣值及原始設定。"""
    result = deepcopy(settings)
    cfg = result["data"]
    cfg["scan_units"] = True
    if latest:
        path = resolve_path(cfg["panel_dir"]) / "latest"
        if not (path / "sources.json").is_file():
            raise FileNotFoundError("請先執行 python -m research.broad.snapshot --latest")
        last = max(pd.read_parquet(path / f"{m.value}.parquet", columns=["date"]).date.max() for m in Market)
        if last.date() > date.today():
            raise ValueError("批次行情日期在未來")
        cfg["panel_dir"] = cfg["cache_dir"] = str(path)
        cfg["reports_dir"] += "/latest"
        result["backtest"]["out_of_sample"][1] = last.date().isoformat()
    return result


def load_panels(directory, universe, end, scan_units=False):
    tickers = tradable_tickers(universe)
    bars = {}
    for m in Market:
        path = directory / f"{m.value}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"缺少 {path}，請先執行 python -m research.broad.snapshot")
        columns = ["symbol", "date", "segment", *COLUMNS]
        table = pd.read_parquet(path, columns=columns + (["unit_factor"] if scan_units else []))
        symbols = {s for s in tickers if market_of(s) == m}
        table = table[table.symbol.isin(symbols) & (table.date <= pd.Timestamp(end))]
        if table.empty or table.duplicated(["symbol", "date"]).any():
            raise ValueError(f"{m.value} 研究池行情缺漏或重複")
        if scan_units:
            # 股票池使用向前累積的含息價。盤後掃描改用各股最新一筆的實際成交單位。
            unit = table.sort_values("date").groupby("symbol").unit_factor.last()
            if unit.isna().any() or (unit <= 0).any():
                raise ValueError("缺少行情還原倍率")
            fields = ["open", "high", "low", "close"]
            table[fields] = table[fields].div(table.symbol.map(unit), axis=0)
        last = table[table.segment == table.groupby("symbol").segment.transform("max")]
        active = last.groupby("symbol").date.agg(["size", "max"])
        valid = active["size"].ge(universe["minimum_sessions"]) & active["max"].eq(table.date.max())
        if valid.sum() < universe["coverage"][m.value]["listed"] / 2:
            raise ValueError(f"{m.value} 可用股票未達五成")
        if symbols - set(table.symbol):
            log.warning("%s 略過整期無報價的標的 %s", m.value, sorted(symbols - set(table.symbol)))
        bars.update({s: group[[*COLUMNS, "segment"]] for s, group in table.set_index("date").sort_index().groupby("symbol")})
    return bars


def treasury_rates(first, end):
    """美國財政部每日 2 年期殖利率。保留首年以前一年的資料供利率差暖身。"""
    base = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv"
    series = []
    for year in range(first.year - 1, end.year + 1):
        url = (f"{base}/{year}/all?type=daily_treasury_yield_curve"
               f"&field_tdr_date_value={year}&page&_format=csv")
        response = requests.get(url, timeout=45)
        response.raise_for_status()
        table = pd.read_csv(StringIO(response.text), usecols=["Date", "2 Yr"])
        table.index = pd.to_datetime(table.Date, format="%m/%d/%Y").rename("date")
        series.append(pd.to_numeric(table["2 Yr"], errors="coerce"))
    rates = pd.concat(series, verify_integrity=True).sort_index().loc[:str(end)].dropna()
    return rates.to_frame("DGS2")


def load_snapshot(settings, universe, end):
    cfg = settings["data"]
    start = date.fromisoformat(cfg["history_start"])
    directory = resolve_path(cfg["panel_dir"])
    bars = load_panels(directory, universe, end, cfg.get("scan_units", False))
    first = min(frame.index[0] for frame in bars.values())
    macro = universe["macro"]
    tickers = list(universe["market_index"].values()) + list(settings["backtest"]["benchmarks"].values())
    base = fetch_many([*tickers, macro["vix"], macro["usdtwd"]], start, end, resolve_path(cfg["cache_dir"]))
    if any(frame.empty for frame in base.values()):
        raise ValueError("基準或總經日 K 缺漏")
    for m in Market:
        index = universe["market_index"][m.value.lower()]
        if max(df.index[-1] for s, df in bars.items() if market_of(s) == m) != base[index].index[-1]:
            raise ValueError(f"{m.value} 批次行情與基準截止日不一致")
    bars.update({s: base[s].loc[first:] for s in tickers})
    series = macro["fred"]["us2y"]

    def rate():
        try:
            response = requests.get(FRED_CSV_URL, params={"id": series}, timeout=45)
            response.raise_for_status()
            frame = parse_fred_csv(response.text, series).loc[str(start):str(end)].to_frame()
        except requests.RequestException:
            if series != "DGS2":
                raise
            log.warning("FRED 無法連線，改用美國財政部 2 年期每日殖利率")
            frame = treasury_rates(first, end)
        if frame.empty or frame.index[-1] < pd.Timestamp(end) - pd.Timedelta(days=7):
            raise ValueError("缺少近期 2 年期殖利率")
        return frame

    rates = cached(f"{series}_{start}_{end}", rate, directory)
    return bars, dict(us2y=rates.iloc[:, 0], vix=base[macro["vix"]].close, usdtwd=base[macro["usdtwd"]].close)
