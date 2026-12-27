"""把日 K 整理成訓練樣本，存成 data/forecast/{市場}.npz。

    python -m quant_trader.forecast.panel

每個樣本是某檔股票的一次預測：當日收盤後、下次開盤前，預測接下來的 K 線與趨勢。
目標一律相對當日收盤，並除以近 20 日波動 × √天數，讓不同波動的股票可以一起訓練。
還沒走完的目標是 NaN：快照最後幾天的樣本只供新資料驗證，不會進入訓練。
"""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from quant_trader.config import FORECAST as CFG
from quant_trader.config import resolve_path
from quant_trader.data import disposition
from quant_trader.data.chips import chips_for
from quant_trader.data.market import PRICE_COLUMNS
from quant_trader.data.quotes import quotes_for
from quant_trader.data.reports import reports_for
from quant_trader.data.universe import bars_for, symbols
from quant_trader.forecast.features import clean, features, market_state, opening_gap
from quant_trader.forecast.impact import IMPACTS, estimate, signals
from quant_trader.forecast.peers import peer_moves

OUT = resolve_path("data/forecast")
CONTEXT, BARS, HORIZONS = CFG["context"], CFG["bars"], CFG["horizons"]
LAST = max(HORIZONS)
FIELDS = [*PRICE_COLUMNS, "volume", "amount"]
# 目標：未來第 1～5 根的開高低收，加上最遠預測日的收盤
TARGETS = [(d, f) for d in range(1, BARS + 1) for f in PRICE_COLUMNS] + [(LAST, "close")]
CLOSES = [TARGETS.index((h, "close")) for h in HORIZONS]
FLAT = 1e-3  # 標準化報酬在此以下視為平盤，不算上漲
WORKERS = 8
RECENT = 1500  # 開盤跳空存檔保留的長度（交易日），足以推估共同因子


def samples(frame, x):
    """可預測日的位置、目標、標籤到期日與波動；視窗與下一根必須在同一段行情內。

    還沒走完或跨段的目標為 NaN，到期日為 NaT。
    """
    close, segment = frame.close, frame.segment
    keep = x.notna().all(axis=1) & (segment == segment.shift(CONTEXT - 1)) & (segment == segment.shift(-1))
    rows = np.flatnonzero(keep)
    vol = np.exp(x.vol20)
    reached = {d: segment == segment.shift(-d) for d in (*range(1, BARS + 1), LAST)}
    target = {f"{f}{d}": (np.log(frame[f].shift(-d) / close) / (vol * d**0.5)).where(reached[d]) for d, f in TARGETS}
    end = frame.index.to_series().shift(-LAST).where(reached[LAST])
    return rows, pd.DataFrame(target).to_numpy(np.float32)[rows], end.to_numpy()[rows], vol.to_numpy(np.float32)[rows]


def stamps(index):
    """Kronos 的時間輸入：分、時、星期、日、月。"""
    return np.stack([index.minute, index.hour, index.day_of_week, index.day, index.month], axis=1).astype(np.int8)


def gaps_of(symbol):
    return opening_gap(clean(bars_for(symbol)))


def gaps_path(market):
    """各股近年的開盤跳空，預測時用來推估當天的共同因子。"""
    return OUT / f"{market}_gaps.parquet"


def live_path(market):
    """預測時另外需要的少量資料：各項訊號影響的最新係數，與最近一天的主要股票和 ETF。"""
    return OUT / f"{market}_live.npz"


def actual_price(close, seen):
    """還原後的收盤價換算成實際價格；seen：有紀錄的日子的實際收盤價。

    以下一個交易日的還原倍數計算，除權息前一天得到的就是隔天的開盤參考價。沒有紀錄的股票是 NaN。
    """
    factor = (seen.where(seen > 0).reindex(close.index) / close).bfill().ffill()
    return close * factor.shift(-1).fillna(factor)


def prepare(symbol, peer, market, state):
    """單一股票的行情與樣本；peer 是其他股票報價推估的跳空，其餘與其他股票無關，可平行處理。"""
    frame = clean(bars_for(symbol))
    if len(frame) <= CONTEXT + LAST:
        return None
    quotes = quotes_for(symbol).join([peer.rename("peer"), opening_gap(frame).rename("open")], how="outer")
    x = features(frame, state, market, reports_for(symbol), quotes, disposition.of(symbol, disposition.dispositions()))
    rows, y, end, vol = samples(frame, x)
    chips = chips_for(symbol)
    return dict(
        symbol=symbol, value=trading_value(frame), columns=x.columns.to_numpy(str),
        bars=frame[FIELDS].to_numpy(np.float32), stamps=stamps(frame.index), segment=frame.segment.to_numpy(np.int32),
        rows=rows, day=frame.index.to_numpy()[rows], y=y, end=end, vol=vol, x=x.to_numpy(np.float32)[rows],
        signal=signals(frame, x, chips).to_numpy(np.float32)[rows], price=actual_price(frame.close, chips.price).to_numpy()[rows],
    )  # fmt: skip


def trading_value(frame):
    return frame.amount.rolling(60, min_periods=40).median()


def liquidity_rank(values, calendar):
    """每日依近 60 日成交值中位數排名；只用當時資料。"""
    return pd.DataFrame(values).reindex(calendar).rank(axis=1, ascending=False)


def trend_labels(y, vol, day, core):
    """[樣本, 2×天數] 的 0／1：收盤上漲；漲幅勝過同日主要股票的中位數（去除大盤共同漲跌）。沒有到期為 NaN。"""
    close = y[:, CLOSES]
    raw = pd.DataFrame(close * vol[:, None] * np.sqrt(HORIZONS))
    median = raw[core].groupby(day[core]).median().reindex(day).to_numpy()
    labels = np.concatenate([close > FLAT, raw.to_numpy() > median], axis=1).astype(np.float32)
    return np.where(np.isfinite(np.tile(close, 2)), labels, np.nan)


def missed(columns, x, y):
    """[樣本, 影響]：原本的預期還差多少，分成沒有報價時的跳空、有報價時的跳空、開盤到收盤。"""
    known = dict(zip(columns, x.T))
    gap, close = (y[:, TARGETS.index((1, field))] for field in ("open", "close"))
    left = gap - known["expected_gap"]
    return np.column_stack([left, left - known["quote_gap"], close - gap])


def build(market):
    settings, state = CFG["markets"][market], market_state(market)
    OUT.mkdir(parents=True, exist_ok=True)
    calendar, funds = settings["calendar"], settings["funds"]
    names = [*symbols(market), *funds]
    known = list(dict.fromkeys([*names, calendar]))
    with ProcessPoolExecutor(WORKERS) as pool:
        gaps = pd.DataFrame(dict(zip(known, pool.map(gaps_of, known, chunksize=20))), state.index, dtype=np.float32)
        quotes = pd.DataFrame({name: quotes_for(name).move for name in known}).reindex(gaps.index)
        gaps[calendar] = quotes[calendar].combine_first(gaps[calendar])  # 指數的開盤值混有還沒成交的股票，開盤前的報價較準
        gaps.tail(RECENT).to_parquet(gaps_path(market))
        peers = peer_moves(gaps, quotes)
        job = partial(prepare, market=market, state=state)
        stocks = [s for s in pool.map(job, names, (peers[name] for name in names), chunksize=20) if s]
    rank = liquidity_rank({s["symbol"]: s["value"] for s in stocks if s["symbol"] not in funds}, state.index)
    rank = rank.reindex(columns=[s["symbol"] for s in stocks], fill_value=0)  # ETF 不參與排名，記為 0
    parts, bars, times, segments, names, offset, break_id = [], [], [], [], [], 0, 0
    for s in stocks:
        position = rank[s["symbol"]].reindex(s["day"]).to_numpy()
        keep = position <= settings["wide"]
        if not keep.any():
            continue
        code = np.full(keep.sum(), len(names))
        parts.append((s["rows"][keep] + offset, code, position[keep], *(s[k][keep] for k in ("day", "end", "vol", "price", "y", "x", "signal"))))
        names.append(s["symbol"])
        bars.append(s["bars"])
        times.append(s["stamps"])
        segments.append(s["segment"] + break_id)
        offset, break_id = offset + len(s["bars"]), segments[-1][-1] + 1
    pos, code, position, day, end, vol, price, y, x, signal = (np.concatenate(p) for p in zip(*parts))
    fund, columns = position == 0, stocks[0]["columns"]
    core = (position <= settings["top"]) & ~fund
    impact, latest = estimate(signal, missed(columns, x, y), day, core)
    leaders = np.array(names)[code[(core | fund) & (day == day.max())]]
    np.savez(live_path(market), leaders=leaders, **latest)
    np.savez(
        OUT / f"{market}.npz", bars=np.concatenate(bars), stamps=np.concatenate(times), segment=np.concatenate(segments),
        symbols=np.array(names), columns=np.array([*columns, *IMPACTS]), x=np.concatenate([x, impact], axis=1),
        pos=pos, code=code, core=core, fund=fund, vol=vol, price=price, y=y,
        day=day.astype("datetime64[D]"), end=end.astype("datetime64[D]"), trend=trend_labels(y, vol, day, core),
    )  # fmt: skip
    print(market, "股票", len(names), "樣本", len(pos), "主要股票樣本", core.sum(), "ETF 樣本", fund.sum(), day.min(), day.max(), flush=True)


def main():
    with ProcessPoolExecutor(1, max_tasks_per_child=1) as pool:  # 每個市場用新的行程，做完就釋放記憶體
        list(pool.map(build, CFG["markets"]))


if __name__ == "__main__":
    main()
