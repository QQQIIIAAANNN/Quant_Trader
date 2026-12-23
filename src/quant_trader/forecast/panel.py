"""把日 K 整理成訓練樣本，存成 data/forecast/{市場}.npz。

    python -m quant_trader.forecast.panel

每個樣本是某檔股票的一次預測：當日收盤後、下次開盤前，預測接下來的 K 線與趨勢。
輸入只用當時已知的資料，包含另一市場在這段空檔走完的交易日；目標一律相對當日收盤，
並除以近 20 日波動 × √天數，讓不同波動的股票可以一起訓練。
"""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from quant_trader.config import FORECAST as CFG
from quant_trader.config import resolve_path
from quant_trader.data.market import PRICE_COLUMNS
from quant_trader.data.universe import bars_for, symbols

OUT = resolve_path("data/forecast")
CONTEXT, BARS, HORIZONS = CFG["context"], CFG["bars"], CFG["horizons"]
LAST = max(HORIZONS)
FIELDS = [*PRICE_COLUMNS, "volume", "amount"]
# 目標：未來第 1～5 根的開高低收，加上最遠預測日的收盤
TARGETS = [(d, f) for d in range(1, BARS + 1) for f in PRICE_COLUMNS] + [(LAST, "close")]
CLOSES = [TARGETS.index((h, "close")) for h in HORIZONS]
MIN_VOL = 0.005
MAX_GAP_DAYS = 30
MAX_JUMP = 0.5  # 單日對數變動超過此值視為資料斷點
FLAT = 1e-3  # 標準化報酬在此以下視為平盤，不算上漲
WORKERS = 8


def clean(bars):
    """去除停牌與異常列；長期停牌或價格斷點之後另起一段，樣本不得跨段。"""
    good = (bars[PRICE_COLUMNS] > 0).all(axis=1) & (bars.volume > 0)
    good &= (bars.high >= bars[["open", "close"]].max(axis=1)) & (bars.low <= bars[["open", "close"]].min(axis=1))
    frame = bars.loc[good, [*PRICE_COLUMNS, "volume"]].astype(float)
    frame["amount"] = frame.volume * frame[PRICE_COLUMNS].mean(axis=1)
    jump = np.log(frame.close).diff().abs() > MAX_JUMP
    gap = frame.index.to_series().diff().dt.days > MAX_GAP_DAYS
    frame["segment"] = (jump | gap).cumsum()
    return frame


def lead_move(days, following, close, lag):
    """另一市場在本市場 days 收盤後、following 開盤前走完的報酬；lag=1 代表它同日期的收盤落在本市場隔天。"""
    logc, shift = np.log(close), pd.Timedelta(days=lag)
    return logc.asof(following - shift).to_numpy() - logc.asof(days - shift).to_numpy()


def market_state(market, load=bars_for):
    """大盤狀態、到下個交易日的天數，與另一市場的空檔報酬（lead 欄）。load：依代號讀取日 K。"""
    settings = CFG["markets"][market]
    close = load(settings["calendar"]).close
    days = close.index
    following = pd.DatetimeIndex([*days[1:], days[-1] + pd.offsets.BDay()])
    logc = np.log(close)
    vol = logc.diff().rolling(20).std().clip(lower=MIN_VOL)
    out = {"index_vol20": np.log(vol), "days_to_next": pd.Series((following - days).days, index=days)}
    out |= {f"index_mom{n}": (logc - logc.shift(n)) / (vol * n**0.5) for n in (1, 5, 20)}
    for i, name in enumerate(settings["leads"]):
        out[f"lead{i}"] = pd.Series(lead_move(days, following, load(name).close, settings["lead_lag"]), index=days)
    return pd.DataFrame(out)


def features(frame, state):
    """Kronos 以外的數值特徵：波動、動能、量能、跳空、大盤與另一市場。"""
    logc = np.log(frame.close)
    ret = logc.diff()
    gap = np.log(frame.open) - logc.shift()
    spread = np.log(frame.high / frame.low)
    vol = {n: ret.rolling(n).std().clip(lower=MIN_VOL) for n in (5, 20, 60)}
    unit = vol[20]
    out = {f"vol{n}": np.log(v) for n, v in vol.items()}
    out |= {f"mom{n}": (logc - logc.shift(n)) / (unit * n**0.5) for n in (1, 5, 20, 60, 120)}
    out |= {f"range{n}": spread.rolling(n).mean() / unit for n in (1, 5, 20)}
    out |= {f"gap{n}": gap.abs().rolling(n).mean() / unit for n in (5, 60)}
    out["volume5"] = np.log(frame.volume.rolling(5).mean() / frame.volume.rolling(60).mean())
    low, high = frame.low.rolling(120).min(), frame.high.rolling(120).max()
    out["position"] = (frame.close - low) / (high - low)
    state = state.reindex(frame.index)
    for name in state.columns[state.columns.str.startswith("lead")]:
        move, past = state[name], state[name].shift()
        beta = gap.rolling(120).cov(past) / past.rolling(120).var()  # 過去的開盤跳空對該市場報酬的敏感度
        out[f"{name}_gap"] = beta * move / unit
        out[name] = move / past.rolling(60).std()
    return pd.DataFrame(state.to_dict("series") | out)


def samples(frame, x):
    """可預測日的位置、目標、標籤到期日與波動；視窗與目標都在同一段行情內。"""
    close, segment = frame.close, frame.segment
    keep = x.notna().all(axis=1) & (segment == segment.shift(CONTEXT - 1)) & (segment == segment.shift(-LAST))
    rows = np.flatnonzero(keep)
    vol = np.exp(x.vol20)
    target = {f"{f}{d}": np.log(frame[f].shift(-d) / close) / (vol * d**0.5) for d, f in TARGETS}
    end = frame.index.to_series().shift(-LAST)
    return rows, pd.DataFrame(target).to_numpy(np.float32)[rows], end.to_numpy()[rows], vol.to_numpy(np.float32)[rows]


def stamps(index):
    """Kronos 的時間輸入：分、時、星期、日、月。"""
    return np.stack([index.minute, index.hour, index.day_of_week, index.day, index.month], axis=1).astype(np.int8)


def prepare(symbol, state):
    """單一股票的行情與樣本；與其他股票無關，可平行處理。"""
    frame = clean(bars_for(symbol))
    if len(frame) <= CONTEXT + LAST:
        return None
    x = features(frame, state)
    rows, y, end, vol = samples(frame, x)
    return dict(
        symbol=symbol, value=frame.amount.rolling(60, min_periods=40).median(), columns=x.columns.to_numpy(str),
        bars=frame[FIELDS].to_numpy(np.float32), stamps=stamps(frame.index), segment=frame.segment.to_numpy(np.int32),
        rows=rows, day=frame.index.to_numpy()[rows], y=y, end=end, vol=vol, x=x.to_numpy(np.float32)[rows],
    )  # fmt: skip


def liquidity_rank(values, calendar):
    """每日依近 60 日成交值中位數排名；只用當時資料。"""
    return pd.DataFrame(values).reindex(calendar).rank(axis=1, ascending=False)


def trend_labels(y, vol, day, core):
    """[樣本, 2×天數]：收盤上漲；漲幅勝過同日主要股票的中位數（去除大盤共同漲跌）。"""
    close = y[:, CLOSES]
    raw = pd.DataFrame(close * vol[:, None] * np.sqrt(HORIZONS))
    median = raw[core].groupby(day[core]).median().reindex(day).to_numpy()
    return np.concatenate([close > FLAT, raw.to_numpy() > median], axis=1)


def build(market):
    settings, state = CFG["markets"][market], market_state(market)
    with ProcessPoolExecutor(WORKERS) as pool:
        stocks = [s for s in pool.map(partial(prepare, state=state), symbols(market), chunksize=20) if s]
    rank = liquidity_rank({s["symbol"]: s["value"] for s in stocks}, state.index)
    parts, bars, times, segments, names, offset, break_id = [], [], [], [], [], 0, 0
    for s in stocks:
        position = rank[s["symbol"]].reindex(s["day"]).to_numpy()
        keep = position <= settings["train_top"]
        if not keep.any():
            continue
        code = np.full(keep.sum(), len(names))
        parts.append((s["rows"][keep] + offset, code, position[keep], *(s[k][keep] for k in ("day", "end", "vol", "y", "x"))))
        names.append(s["symbol"])
        bars.append(s["bars"])
        times.append(s["stamps"])
        segments.append(s["segment"] + break_id)
        offset, break_id = offset + len(s["bars"]), segments[-1][-1] + 1
    pos, code, position, day, end, vol, y, x = (np.concatenate(p) for p in zip(*parts))
    core = position <= settings["top"]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT / f"{market}.npz", bars=np.concatenate(bars), stamps=np.concatenate(times), segment=np.concatenate(segments),
        symbols=np.array(names), columns=stocks[0]["columns"], pos=pos, code=code, core=core, vol=vol, y=y, x=x,
        day=day.astype("datetime64[D]"), end=end.astype("datetime64[D]"), trend=trend_labels(y, vol, day, core),
    )  # fmt: skip
    print(market, "股票", len(names), "樣本", len(pos), "主要股票樣本", core.sum(), day.min(), day.max(), flush=True)


def main():
    for market in CFG["markets"]:
        build(market)


if __name__ == "__main__":
    main()
