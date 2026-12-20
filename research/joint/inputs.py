"""同一列描述一個市場某日的指數或個股，每個交易日只建一筆指數樣本。"""
import numpy as np
import pandas as pd

from quant_trader.config import CONFIG_DIR, load_yaml, resolve_path
from quant_trader.signals.technical import bollinger, relative_strength_index, stochastic_kd
from research.indexed.encode import CFG, series
from research.indexed.panel import cached_states, features, labels
from research.joint.chips import DATASET, MARGIN, TOTAL, path

SPEC = load_yaml(CONFIG_DIR / "joint.yaml")
OUT = resolve_path("reports/joint_technical")
H = CFG["horizons"]


def strength(bars, window):
    """Wilder 平滑。DI 差代表方向，ADX 只表示趨勢強度。"""
    def smooth(x):
        return x.ewm(alpha=1/window, adjust=False, min_periods=window).mean()

    up, down = bars.high.diff(), -bars.low.diff()
    plus = up.where((up > down) & (up > 0), 0.)
    minus = down.where((down > up) & (down > 0), 0.)
    prev = bars.close.shift()
    tr = pd.concat([bars.high-bars.low, (bars.high-prev).abs(), (bars.low-prev).abs()], axis=1).max(axis=1)
    atr = smooth(tr).clip(lower=1e-10)
    p, m = 100*smooth(plus)/atr, 100*smooth(minus)/atr
    dx = 100*(p-m).abs() / (p+m).clip(lower=1e-10)
    return p-m, smooth(dx)


def technical(bars):
    close = bars.close
    values = {}
    for n in SPEC["ma"]:
        avg = close.rolling(n).mean()
        values[f"bias{n}"] = close / avg - 1
        values[f"slope{n}"] = avg / avg.shift(SPEC["slope_days"]) - 1
    rsi = relative_strength_index(close, SPEC["rsi"])
    values["rsi"] = rsi
    values["rsi_change"] = rsi.diff(SPEC["slope_days"])
    values["di"], values["adx"] = strength(bars, SPEC["adx"])
    k, d = stochastic_kd(bars, *SPEC["kd"])
    mid, upper, lower = bollinger(close, *SPEC["bollinger"])
    width = upper - lower
    values.update(k=k, d=d, kd=k-d, position=(close-mid)/width.clip(lower=1e-9), width=width/mid)
    vol = bars.volume
    sign = np.sign(close.diff())
    for n in SPEC["volume"]:
        roll = vol.rolling(n).sum()
        values[f"volume{n}"] = np.log1p(vol) - np.log1p(roll/n)
        values[f"balance{n}"] = (vol*sign).rolling(n).sum() / roll.clip(lower=1.)
    return pd.DataFrame(values)


def institutions(rows):
    """自營商舊制單欄優先，新制須自營及避險兩欄都有值。不同類別以各自買賣總量正規化。"""
    if rows.duplicated(["date", "name"]).any():
        raise ValueError("同日重複法人分類")
    result = {}
    for col in ("buy", "sell"):
        pivot = rows.pivot(index="date", columns="name", values=col)
        def get(name):
            return pivot.get(name, pd.Series(np.nan, index=pivot.index))
        result["foreign_"+col] = get("Foreign_Investor") + get("Foreign_Dealer_Self").fillna(0)
        result["trust_"+col] = get("Investment_Trust")
        result["dealer_"+col] = get("Dealer").fillna(get("Dealer_self") + get("Dealer_Hedging"))
    return pd.DataFrame(result)


def flow_features(rows, calendar, margin=False):
    """先按本地交易日對齊再落後一天；缺漏不可視為零買賣。"""
    result = {}
    if margin:
        f = rows.set_index("date").reindex(calendar).shift(1)
        pairs = {"margin": ("MarginPurchaseBuy", "MarginPurchaseSell"),
                 "short": ("ShortSaleSell", "ShortSaleBuy")}
    else:
        f = institutions(rows).reindex(calendar).shift(1)
        pairs = {p: (p+"_buy", p+"_sell") for p in ("foreign", "trust", "dealer")}
    for name, (left, right) in pairs.items():
        for n in SPEC["flow_days"]:
            a, b = f[left].rolling(n).sum(), f[right].rolling(n).sum()
            result[f"{name}_{n}"] = (a-b) / (a+b).clip(lower=1)
    return pd.DataFrame(result)


def archived(symbol, calendar, index=False):
    parts = []
    for dataset in ([TOTAL] if index else [DATASET, MARGIN]):
        rows = pd.read_parquet(path(dataset, symbol))
        parts.append(flow_features(rows, calendar, dataset == MARGIN))
    return pd.concat(parts, axis=1)


def inputs(bars, benchmark, secondary, market, is_index, local=None, aggregate=None):
    x, z = features(bars, benchmark, secondary)
    stock = bars.reindex(benchmark.index)
    # 美股有額外科技指數。台股沒有，兩地使用同一組欄位與參數。
    for h in [1, 5, 20]:
        if secondary is None:
            z[f"spread{h}"] = 0.
    base = pd.concat([x.add_prefix("own_"), z.add_prefix("idx_")], axis=1)
    base["is_index"] = float(is_index)
    base["is_tw"] = float(market == "TW")
    # 技術欄位要求近 65 日連續收盤，避免缺日跨越視窗及斷點。
    history = max(SPEC["ma"]) + SPEC["slope_days"]
    continuous = stock.segment.eq(stock.segment.shift(history-1)) & stock.close.rolling(history).count().eq(history)
    base = base.loc[continuous]
    frame = pd.concat([base, technical(stock).add_prefix("tech_own_"),
                       technical(benchmark).add_prefix("tech_idx_")], axis=1)
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    if local is not None:
        frame = frame.join(local.add_prefix("local_"))
    if aggregate is not None:
        frame = frame.join(aggregate.add_prefix("total_"))
    return frame


def panel(blind):
    frames, states, indices = [], [], []
    offset = 0
    for m, spec in CFG["markets"].items():
        name = spec["index"]
        index = series(name, m)
        dates, vec = cached_states(name, index)
        indices.append(vec)
        if blind:
            index = index[index.index < CFG["holdout"]]
        second = series(spec["secondary"], m) if "secondary" in spec else None
        total = archived(name, index.index, True) if m == "TW" else None
        for symbol in [name, *spec["symbols"]]:
            main = symbol == name
            bars = index if main else series(symbol, m)
            keys, state = (dates, vec) if main else cached_states(symbol, bars)
            local = archived(symbol, index.index) if not main and m == "TW" else None
            f = inputs(bars, index, second, m, main, local, total)
            f = f.loc[f.index.intersection(keys).intersection(dates)]
            for h in H:
                f = f.join(labels(bars, index, h))
            # 只用於訓練目標。收盤形成訊號，下一個開盤到第 21 個開盤的相對報酬。
            opening = bars.open.reindex(index.index)
            future = opening.shift(-1-CFG["primary"]) / opening.shift(-1) - 1
            f["relative_target"] = future.reindex(f.index).where(f[f"end{max(H)}"].notna())
            pos = offset + dates.get_indexer(f.index)
            frames.append(f.assign(market=m, symbol=symbol, pos=pos, day=index.index.get_indexer(f.index)))
            states.append(state[keys.get_indexer(f.index)])
        offset += len(dates)
    frame = pd.concat(frames).rename_axis("date").reset_index()
    return frame, np.concatenate(states), np.concatenate(indices)
