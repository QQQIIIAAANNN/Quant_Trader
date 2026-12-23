"""台股法人淨買超占成交量比率的短期研究，不改變交易訊號。"""

import numpy as np
import pandas as pd

from quant_trader.data.chips import FLOW_COLUMNS
from quant_trader.models import Market, MarketData


def flow_features(flows: pd.DataFrame, volume: pd.Series, windows: list[int]) -> pd.DataFrame:
    """依交易日對齊，遇缺漏保留缺值，收盤後公布的籌碼延後一個交易日。"""
    aligned = flows[FLOW_COLUMNS].reindex(volume.index)
    volume = volume.where(volume > 0)
    return pd.DataFrame({
        f"{column}_{window}": (aligned[column].rolling(window).sum() / volume.rolling(window).sum()).shift()
        for column in FLOW_COLUMNS for window in windows
    })


def study_flows(data: MarketData, flows: dict, params: dict, start, end) -> pd.DataFrame:
    if data.market != Market.TW:
        raise ValueError("FinMind 三大法人僅適用台股")
    frames = []
    for ticker, bars in data.bars.items():
        if ticker not in flows or flows[ticker].empty:
            continue
        signals = flow_features(flows[ticker], bars["volume"], params["flow_windows"])
        prices = bars.loc[pd.Timestamp(start):pd.Timestamp(end)]
        for h in params["horizons"]:
            fwd = prices["close"].shift(-h) / prices["open"].shift(-1) - 1
            frame = signals.loc[prices.index].assign(
                ticker=ticker, horizon=h, fwd=fwd, regime=data.regime.map(lambda r: r.value)
            )
            frames.append(frame)
    if not frames:
        raise ValueError("無台股三大法人資料，請確認 FinMind 連線或額度")
    panel = pd.concat(frames).rename_axis("date").reset_index()
    panel = panel.melt(id_vars=["date", "ticker", "horizon", "regime", "fwd"], var_name="signal")
    panel = panel.replace([np.inf, -np.inf], np.nan).dropna()
    if panel.empty:
        raise ValueError("期間內無可配對的籌碼與報酬")
    rows = []
    for (regime, horizon, signal), group in panel.groupby(["regime", "horizon", "signal"]):
        ranks = group.groupby("date")[["value", "fwd"]].rank()
        centered = ranks - ranks.groupby(group.date).transform("mean")
        xy = (centered.value * centered.fwd).groupby(group.date).sum()
        xx = centered.pow(2).groupby(group.date).sum()
        rank_ic = xy / np.sqrt(xx.value * xx.fwd).replace(0, np.nan)
        net_buy = group.loc[group.value > 0, "fwd"]
        rows.append({
            "regime": regime, "horizon": horizon, "signal": signal,
            "n": len(group), "symbols": group.ticker.nunique(), "rank_days": rank_ic.count(),
            "rank_ic": rank_ic.mean(), "buy_n": len(net_buy), "buy_win": (net_buy > 0).mean(),
            "buy_return": net_buy.mean(), "all_return": group.fwd.mean(),
        })
    return pd.DataFrame(rows)
