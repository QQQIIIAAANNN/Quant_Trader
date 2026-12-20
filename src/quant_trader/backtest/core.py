"""核心池行情與總經日曆。"""

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import partial

import pandas as pd
import requests

from quant_trader.backtest.dataset import _prepare_bars
from quant_trader.config import CONFIG_DIR, load_profile, load_yaml, resolve_path
from quant_trader.data.macro import FRED_CSV_URL, parse_fred_csv
from quant_trader.data.market import fetch_many
from quant_trader.data.store import cached
from quant_trader.models import Market
from quant_trader.signals import regime

END = date(2026, 11, 30)
PERIODS = {
    "IS": ("2007-01-01", "2016-12-31"),
    "OOS": ("2017-01-01", "2025-12-18"),
    "holdout": ("2025-12-19", "2026-11-30"),
}


def settings():
    base, _ = load_profile("stocks")
    base["portfolio"] = load_yaml(CONFIG_DIR / "portfolio.yaml")
    return base


def load_core(end=END, start=date(2003, 1, 1), *, snapshot=True):
    cfg = settings()
    universe = load_yaml(CONFIG_DIR / "universe_core.yaml")
    cache = resolve_path(cfg["data"]["cache_dir"]) if snapshot else None
    names = set(cfg["backtest"]["benchmarks"].values()) | set(universe["market_index"].values())
    for item in universe["markets"].values():
        names.update(item["symbols"])
    fetch = partial(fetch_many, start=start, end=end, cache_dir=cache)
    with ThreadPoolExecutor(5) as pool:
        bars = {k: v for batch in pool.map(fetch, [[n] for n in sorted(names)]) for k, v in batch.items()}

    macro = {"us2y": cached(f"fred_DGS2_{start}_{end}", lambda: rates(start, end), cache).iloc[:, 0]}
    keys = universe["macro"]
    quotes = fetch([keys["vix"], keys["usdtwd"]])
    macro.update({k: quotes[keys[k]].close for k in ("vix", "usdtwd")})
    missing = [s for s, frame in {**bars, **macro}.items() if frame.empty]
    if missing:
        raise ValueError(f"缺少行情或總經資料 {missing}")
    indices = universe["market_index"]
    components = regime.component_scores(
        bars[indices["us"]].close, bars[indices["tw"]].close, macro, cfg["regime"]
    )
    for market in Market:
        item = universe["markets"][market.value]
        calendar = bars[item["index"]].index
        labels = regime.classify(regime.regime_score(components, calendar, market), cfg["regime"])
        prices = {
            s: _prepare_bars(bars[s], calendar, cfg)[
                ["open", "close", "volume", "atr", "rs_return", "macd_ok", "pullback", "breakout"]
            ]
            for s in item["symbols"]
        }
        bench = bars[cfg["backtest"]["benchmarks"][market.value]].reindex(calendar)
        yield dict(
            cfg,
            market=market.value,
            bars=prices,
            calendar=calendar,
            sectors=item["sectors"],
            regimes=labels,
            benchmark=bench,
        )


def rates(start, end):
    """FRED 發布有落差，斷線時只接受同一來源且距終日不逾五日的完整快取。"""
    path = resolve_path("data/cache/fred_DGS2_latest.csv")
    try:
        response = requests.get(FRED_CSV_URL, params={"id": "DGS2"}, timeout=30)
        response.raise_for_status()
        data = parse_fred_csv(response.text, "DGS2")
        if data.empty or data.index[-1].date() < end - timedelta(days=5):
            raise ValueError("DGS2 行情過期")
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(response.text, encoding="utf-8")
        temp.replace(path)
    except requests.RequestException:
        if not path.is_file():
            raise
        data = parse_fred_csv(path.read_text(encoding="utf-8"), "DGS2")
        logging.warning("FRED 暫時無法使用，改讀已取得的 DGS2，末日 %s", data.index[-1].date())
    sliced = data.loc[pd.Timestamp(start):pd.Timestamp(end)]
    if (
        sliced.empty
        or sliced.index[-1].date() < end - timedelta(days=5)
        or sliced.index[0].date() > start + timedelta(days=5)
    ):
        raise ValueError("DGS2 缺少近期行情或起始資料")
    return sliced.to_frame()
