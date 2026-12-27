"""個股的訊號和隔天的漲跌通常有什麼關係：由全部主要股票一起估計。

訊號是台股的籌碼變動，與個股自己最近的習性（開盤常比預期高或低、開盤後常漲或跌）。
單一股票的紀錄雜訊太大，看不出影響；同一天內各股互相比較（扣掉當天的平均）就很穩定。
係數逐日更新，第 t 日只用 t 日以前已經實現的結果。
"""

import numpy as np
import pandas as pd

from quant_trader.data.chips import BALANCES, FLOWS, ORDERS
from quant_trader.forecast.features import opening_gap

IMPACTS = ["impact_gap", "impact_quoted", "impact_body"]  # 沒有報價時的跳空、有報價時還差多少、開盤到收盤
USUAL, WEEK = 120, 5  # 籌碼平常的大小取近幾個交易日的方均根；近一週的平均
CLIP = 8.0  # 籌碼變動截斷在平常的幾倍
AFTER = 5.0  # 盤後委託的截斷；1 代表淨額是平常成交量的 1%，5 是 25%
HABIT = 20  # 個股習性每隔幾個交易日減半
LIMIT = 0.5  # 漲跌截斷在日波動的幾倍；看通常往哪個方向，不受少數大漲大跌左右
MEMORY, PENALTY = 250, 200  # 估計影響時，過去資料權重的半衰期（交易日）；嶺迴歸的懲罰
LOT = 1000  # 一張的股數


def after_signals(chips, volume):
    """盤後還想用收盤價買進（負的是賣出）多少：相對平常成交量的大小，與占全部盤後委託的比例。"""
    wanted = chips.after_buy - chips.after_sell
    size = np.sign(wanted) * np.sqrt(100 * wanted.abs() / volume)
    return pd.DataFrame(dict(after=size.clip(-AFTER, AFTER), after_share=wanted / (chips[list(ORDERS)].sum(axis=1) + 1)))


def chip_signals(frame, chips):
    """買賣超與融資融券餘額的變動，除以各自平常的大小；連同盤後的委託，取當天與近一週平均。融資水位是餘額相對平常成交量。"""
    volume = frame.volume.rolling(60, min_periods=20).mean() / LOT
    today = chips[list(FLOWS)].join(chips[list(BALANCES)].diff())
    usual = np.sqrt((today**2).rolling(USUAL, min_periods=20).mean()).clip(lower=1)
    today = (today / usual).clip(-CLIP, CLIP).join(after_signals(chips, volume.reindex(chips.index)))
    out = today.join(today.rolling(WEEK, min_periods=1).mean(), rsuffix="_week").reindex(frame.index)
    return out.assign(margin_level=np.log((chips.margin.reindex(frame.index) + 1) / volume))


def habit_signals(frame, x):
    """最近的跳空比預期多出多少、開盤到收盤漲跌多少；近期的權重較大，並放大到和單日漲跌相同的幅度。"""
    unit = np.exp(x.vol20)
    missed = opening_gap(frame) / unit.shift() - (x.expected_gap + x.quote_gap).shift()
    recent = pd.DataFrame(dict(habit_gap=missed, habit_body=np.log(frame.close / frame.open) / unit.shift()))
    scale = (2 * HABIT / np.log(2)) ** 0.5
    return recent.clip(-LIMIT, LIMIT).fillna(0).ewm(halflife=HABIT).mean() * scale


def signals(frame, x, chips):
    """每天的訊號，沒有資料是 NaN。x：features 的輸出。"""
    return chip_signals(frame, chips).join(habit_signals(frame, x))


def effect(signal, center, weights):
    """訊號超出平常水準的部分乘上係數；沒有資料的當作平常水準。"""
    return np.nan_to_num(signal - center) @ weights


def estimate(signal, moves, day, core):
    """逐日推估每個樣本的影響 [樣本, 影響]，另回傳用到全部資料的水準與係數，供快照之後的預測。

    signal：[樣本, 訊號]；moves：[樣本, 影響] 實際漲跌減去原本的預期；core：用來估計的主要股票。
    """
    size, decay = signal.shape[1], 0.5 ** (1 / MEMORY)
    gram, cross = np.zeros((size, size)), np.zeros((size, moves.shape[1]))
    total, count, out = np.zeros(size), np.zeros(size), np.zeros(moves.shape, np.float32)

    def latest():
        return dict(center=total / np.maximum(count, 1), weights=np.linalg.solve(gram + PENALTY * np.eye(size), cross))

    for rows in np.split(np.argsort(day, kind="stable"), np.cumsum(np.unique(day, return_counts=True)[1])[:-1]):
        out[rows] = effect(signal[rows], **latest())
        rows = rows[core[rows]]
        z, y = signal[rows].astype(float), moves[rows].clip(-LIMIT, LIMIT).astype(float)
        seen, amount = np.isfinite(z).sum(axis=0), np.nansum(z, axis=0)
        z, y = np.nan_to_num(z - amount / np.maximum(seen, 1)), y - y.sum(axis=0) / max(len(y), 1)
        gram, cross = decay * gram + z.T @ z, decay * cross + z.T @ y
        total, count = decay * total + amount, decay * count + seen
    return out, latest()
