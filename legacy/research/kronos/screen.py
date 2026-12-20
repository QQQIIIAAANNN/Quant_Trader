"""在預測頁的收盤快照重用盤後篩選器，完全不讀取模型輸出。"""
from datetime import date
import logging

import pandas as pd
import requests

from quant_trader.backtest.dataset import build_market_data
from quant_trader.config import chains_of, load_profile, market_of, tradable_tickers
from quant_trader.data.macro import fetch_fred
from quant_trader.data.market import clean_ohlcv, fetch_many
from quant_trader.data.store import cached
from quant_trader.models import Market, Regime
from quant_trader.signals.regime import exposure_cap
from quant_trader.signals.technical import CONDITION_COLUMNS
from quant_trader.strategy.selection import matched_setup, select_candidates

log = logging.getLogger(__name__)
LABELS = {"macd": "MACD", "trend": "均線趨勢", "pullback": "拉回", "breakout": "放量突破"}


def _environment(universe, days, root):
    # 台股收盤、美股尚未收盤時，不能預先建立美股當日的收盤快取。
    tw_end, us_end = days[Market.TW].date(), days[Market.US].date()
    tw = universe["market_index"]["tw"]
    params = universe["macro"]
    index = fetch_many([tw], date(tw_end.year - 2, 1, 1), tw_end, root / str(tw_end) / "macro")[tw]
    start = date(us_end.year - 2, 1, 1)
    folder = root / str(us_end) / "macro"
    quotes = fetch_many([params["vix"], params["usdtwd"]], start, us_end, folder)
    rate = params["fred"]["us2y"]
    us2y = cached(rate, lambda: fetch_fred(rate, start, us_end).to_frame(), folder)
    macro = {key: quotes[params[key]].close for key in ("vix", "usdtwd")}
    macro["us2y"] = us2y.iloc[:, 0].dropna()
    return tw, index, macro


def _macro_dates(market, day, macro):
    """與 regime_score 使用相同的跨市場時差，無近期資料時停止判讀。"""
    cutoff = day - pd.Timedelta(days=int(market is Market.TW))
    dates = {}
    for key, series in macro.items():
        visible = series.loc[:cutoff].dropna()
        if len(visible) < 21 or cutoff - visible.index[-1] > pd.Timedelta(days=7):
            raise ValueError(f"{key} 近期資料不足")
        dates[key] = str(visible.index[-1].date())
    return dates


def explain(data, day, settings, universe, profile, flows):
    """列出每一檔通過或未通過的原因。是否入選由正式篩選器決定。"""
    regime = data.regime.at[day]
    candidates = [] if regime is Regime.RISK_OFF else select_candidates(data, day, set(), settings)
    ranks = {c.ticker: i for i, c in enumerate(candidates, start=1)}
    tech, chips = settings["technical"], settings["chips"]
    threshold = settings["supply_chain"]["min_strength"] if data.market is Market.TW else None
    returns = pd.Series({t: bars.at[day, "rs_return"] for t, bars in data.bars.items()})
    rank = returns.rank(ascending=False, method="min")
    previous = data.calendar[data.calendar < day]
    rows = {}
    for ticker, bars in data.bars.items():
        bar = bars.loc[day]
        if pd.isna(bar.close):
            continue
        setup = matched_setup(bar, tech["setups"])
        strength = float(data.chain[ticker].at[day])
        reasons = []
        if regime is Regime.RISK_OFF:
            reasons.append("總經限制開倉")
        if threshold is not None and strength <= threshold:
            reasons.append("產業鏈未達門檻")
        for name in tech["filters"]:
            if not bar[CONDITION_COLUMNS[name]]:
                reasons.append(f"{LABELS.get(name, name)} 未通過")
        if setup is None:
            names = "、".join(LABELS.get(name, name) for name in tech["setups"])
            reasons.append(f"{names}未觸發")
        if pd.isna(bar.atr):
            reasons.append("ATR 資料不足")
        if ticker in data.sentiment and data.sentiment[ticker].at[day, "veto"]:
            reasons.append("新聞否決")

        chip = None
        if ticker in data.chips and ticker in flows:
            window = max(chips["net_window"], chips["trust_streak"])
            used = flows[ticker].reindex(previous[-window:])[["foreign_net", "trust_net"]]
            if len(used) == window and used.notna().all().all():
                chip = float(data.chips[ticker].at[day])
        rows[ticker] = dict(
            profile=profile, candidate=ranks.get(ticker), reasons=reasons,
            setup=LABELS.get(setup.value.lower(), setup.value) if setup else None,
            technical={name: bool(bar[CONDITION_COLUMNS[name]]) for name in tech["filters"] + tech["setups"]},
            chain=strength, chains=[universe["chains"][c]["name"] for c in chains_of(ticker, universe)],
            chain_gate=threshold, chip=chip, chip_day=str(previous[-1].date()) if chip is not None else None,
            rs_rank=int(rank[ticker]) if pd.notna(rank[ticker]) else None,
            rs_count=int(returns.count()), rs_window=settings["scoring"]["rs_window"],
            rsi=float(bar.rsi) if pd.notna(bar.rsi) else None,
            atr_pct=float(bar.atr / bar.close) if pd.notna(bar.atr) else None,
            regime=regime.value, cap=exposure_cap(regime, settings["regime"]),
        )
    return rows


def _complete(bars, day, market, settings, universe):
    """確認兩地指數、產業鏈及同組股票均有足夠的已收盤行情。"""
    us, tw = (bars[universe["market_index"][key]] for key in ("us", "tw"))
    cutoff = day - pd.Timedelta(days=int(market is Market.TW))
    us_days = us.index[us.index <= cutoff]
    if min(len(us_days), len(tw.loc[:day])) < settings["regime"]["ma_long"]:
        return False
    tech = settings["technical"]
    history = max(settings["scoring"]["rs_window"] + 1, tech["atr_window"])
    if "trend" in tech["filters"] + tech["setups"]:
        history = max(history, tech["ma_long"] + tech["ma_slope_window"])
    chain = settings["supply_chain"]
    for ticker in tradable_tickers(universe):
        if market_of(ticker) is market:
            last, count = day, history
        elif market_of(ticker) is Market.US and chain["min_strength"] is not None:
            last, count = us_days[-1], max(chain["leader_ma"], chain["leader_return_window"] + 1)
        else:
            continue
        frame = bars[ticker].loc[:last]
        if last not in frame.index or not frame.at[last, "volume"] > 0 or (frame.volume > 0).sum() < count:
            return False
    return True


def screen(frames, days, root, flows=None):
    """只在完整市場橫斷面上計算，避免部分標的下載讓排名失真。"""
    if not all(m in days for m in Market) or "SPY" not in frames:
        return {}
    _, stocks = load_profile("stocks")
    try:
        tw, index, macro = _environment(stocks, days, root)
    except (KeyError, ValueError, OSError, requests.RequestException) as exc:
        log.warning("總經快照不完整，略過策略判讀（%s）", type(exc).__name__)
        return {}
    bars = {t: clean_ohlcv(frame.loc[:days[market_of(t)]]) for t, frame in frames.items()}
    bars[tw] = index.loc[:days[Market.TW]]
    if any(days[m] not in bars[s].index for m, s in [(Market.US, "SPY"), (Market.TW, tw)]):
        log.warning("缺少同期指數，略過策略判讀")
        return {}
    flows = {t: f for t, f in (flows or {}).items() if f is not None and
             {"foreign_net", "trust_net"}.issubset(f.columns)}
    out = {}
    for profile in ("stocks", "etf"):
        settings, universe = load_profile(profile)
        tickers = tradable_tickers(universe)
        if settings["sentiment"]["enabled"] or not set(tickers).issubset(bars):
            log.warning("%s 需完整價格與訊號，略過策略判讀", profile)
            continue
        for market, day in days.items():
            if settings["backtest"]["benchmarks"][market.value] not in bars:
                continue
            if not _complete(bars, day, market, settings, universe):
                log.warning("%s %s 缺少收盤或指標所需行情，略過策略判讀", market.value, profile)
                continue
            try:
                macro_dates = _macro_dates(market, day, macro)
            except ValueError as exc:
                log.warning("%s %s，略過策略判讀", market.value, exc)
                continue
            data = build_market_data(market, bars, macro, settings, universe, flows)
            rows = explain(data, day, settings, universe, profile, flows)
            for ticker, row in rows.items():
                out[ticker] = dict(row, macro_dates=macro_dates)
    return out
