"""組裝各市場的 MarketData：抓資料 → 指標 → 訊號 → 對齊日曆。"""

from dataclasses import dataclass
from datetime import date

import pandas as pd

from quant_trader.config import chains_of, market_of, resolve_path, tradable_tickers
from quant_trader.data.chips import fetch_flows_many
from quant_trader.data.macro import fetch_macro
from quant_trader.data.market import fetch_many
from quant_trader.models import Market, MarketData
from quant_trader.signals import regime, technical
from quant_trader.signals.chips import chip_score
from quant_trader.signals.sentiment import daily_sentiment, load_scores
from quant_trader.signals.supply_chain import chain_strength
from quant_trader.signals.timing import align_next_day, align_same_day


@dataclass
class RawData:
    """連網取得的原始資料。參數掃描時只抓一次，每組參數各自重算訊號。"""

    bars: dict[str, pd.DataFrame]
    macro: dict[str, pd.Series]
    flows: dict[str, pd.DataFrame]
    news_scores: pd.DataFrame | None


def load_dataset(settings: dict, universe: dict, end: date) -> dict[Market, MarketData]:
    return build_dataset(load_raw(settings, universe, end), settings, universe)


def load_raw(settings: dict, universe: dict, end: date) -> RawData:
    """從 settings.data.history_start 抓到 end。

    end 為今天或之後時不使用快取（當日資料可能尚未收盤）。
    """
    start = date.fromisoformat(settings["data"]["history_start"])
    cache_dir = resolve_path(settings["data"]["cache_dir"]) if end < date.today() else None
    indices = universe["market_index"]
    leaders = [t for chain in universe["chains"].values() for t in chain["leaders"]]
    benchmarks = list(settings["backtest"]["benchmarks"].values())
    tickers = tradable_tickers(universe) + leaders + benchmarks + [indices["us"], indices["tw"]]

    flows = {}
    if settings["chips"]["enabled"]:
        tw_tickers = [t for t in tradable_tickers(universe) if market_of(t) is Market.TW]
        flows = fetch_flows_many(tw_tickers, start, end, cache_dir)
    news_scores = None
    if settings["sentiment"]["enabled"]:
        news_scores = load_scores(resolve_path(settings["data"]["news_scores_dir"]))
    return RawData(
        bars=fetch_many(tickers, start, end, cache_dir),
        macro=fetch_macro(universe, start, end, cache_dir),
        flows=flows,
        news_scores=news_scores,
    )


def snapshot_end(settings: dict) -> date:
    """回測與掃描一律抓到樣本外終點，樣本內外共用同一份資料快照。

    Yahoo 還原價每次下載約有 1e-6 的相對誤差，分開下載會讓台股平盤的比較結果不一致。
    訊號只用當日以前的資料，模擬也停在各期間終點，多抓的資料不會被看到。
    """
    return pd.Timestamp(settings["backtest"]["out_of_sample"][1]).date()


def build_dataset(raw: RawData, settings: dict, universe: dict) -> dict[Market, MarketData]:
    return {
        market: build_market_data(market, raw.bars, raw.macro, settings, universe, raw.flows, raw.news_scores)
        for market in Market
    }


def build_market_data(
    market: Market,
    bars: dict[str, pd.DataFrame],
    macro: dict[str, pd.Series],
    settings: dict,
    universe: dict,
    flows: dict[str, pd.DataFrame] | None = None,
    news_scores: pd.DataFrame | None = None,
) -> MarketData:
    """純計算，不連網（方便測試）。

    flows：台股三大法人買賣超，缺少時籌碼分數為 0。
    news_scores：新聞評分存檔，缺少時情緒分數為 0、不否決。
    """
    indices = universe["market_index"]
    calendar = bars[indices[market.value.lower()]].index
    us_index, tw_index = bars[indices["us"]]["close"], bars[indices["tw"]]["close"]

    components = regime.component_scores(us_index, tw_index, macro, settings["regime"])
    regimes = regime.classify(regime.regime_score(components, calendar, market), settings["regime"])

    chain_series = _chain_series(bars, universe, settings, calendar, market)
    tickers = [t for t in tradable_tickers(universe) if market_of(t) is market]
    return MarketData(
        market=market,
        calendar=calendar,
        bars={t: _prepare_bars(bars[t], calendar, settings) for t in tickers},
        regime=regimes,
        chain={t: _max_chain(t, chain_series, universe, calendar) for t in tickers},
        primary_chain={t: next(iter(chains_of(t, universe)), None) for t in tickers},
        benchmark=bars[settings["backtest"]["benchmarks"][market.value]]["close"].reindex(calendar),
        chips={
            t: chip_score(flows[t].reindex(calendar), settings["chips"]).fillna(0.0)
            for t in tickers
            if settings["chips"]["enabled"] and flows and t in flows
        },
        sentiment=_sentiment(news_scores, tickers, calendar, settings["sentiment"]),
    )


def _sentiment(news_scores, tickers, calendar, params) -> dict[str, pd.DataFrame]:
    if news_scores is None or news_scores.empty:
        return {}
    return daily_sentiment(news_scores[news_scores["ticker"].isin(tickers)], calendar, params)


def _prepare_bars(ohlcv: pd.DataFrame, calendar: pd.DatetimeIndex, settings: dict) -> pd.DataFrame:
    params = settings["technical"]
    # 停牌期間的重複報價不能壓低 ATR，亦不算有效交易日。
    traded = ohlcv.loc[ohlcv["volume"] > 0]
    frame = technical.add_signals(technical.add_indicators(traded, params), params)
    frame["rs_return"] = frame["close"].pct_change(settings["scoring"]["rs_window"])
    frame = frame.reindex(calendar)
    frame[technical.SIGNAL_COLUMNS] = frame[technical.SIGNAL_COLUMNS].fillna(False).astype(bool)
    return frame


def _chain_series(bars, universe, settings, calendar, market) -> dict[str, pd.Series]:
    """各產業鏈強度，對齊到市場日曆（台股只能用前一個美股交易日）。"""
    align = align_next_day if market is Market.TW else align_same_day
    return {
        chain_id: align(
            chain_strength({t: bars[t]["close"] for t in chain["leaders"]}, settings["supply_chain"]), calendar
        ).fillna(0.0)
        for chain_id, chain in universe["chains"].items()
    }


def _max_chain(ticker: str, chain_series: dict[str, pd.Series], universe: dict, calendar) -> pd.Series:
    series = [chain_series[c] for c in chains_of(ticker, universe)]
    if not series:
        return pd.Series(0.0, index=calendar)
    return pd.concat(series, axis=1).max(axis=1)
