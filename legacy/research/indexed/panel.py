"""個股、大盤同收盤日對齊。特徵與標籤分開製作。"""
import numpy as np
import pandas as pd

from quant_trader.signals.prices import above
from research.indexed.encode import CFG, cache_path, series


def returns(price, days=1):
    return price.pct_change(days, fill_method=None)


def price_features(bars):
    c = bars.close
    daily = returns(c)
    return pd.DataFrame({
        "d1": daily, "d5": returns(c, 5), "d20": returns(c, 20), "d60": returns(c, 60),
        "v10": daily.rolling(10).std(), "v60": daily.rolling(60).std(),
        "dd": c / c.rolling(60).max() - 1, "gap": bars.open / c.shift() - 1,
        "range": (bars.high - bars.low) / c, "body": c / bars.open - 1,
    })


def features(bars, index, secondary=None):
    """缺指數時不沿用前值。下行 beta 只看近 60 個交易日指數跌的日子。"""
    stock = bars.reindex(index.index)
    x = price_features(stock)
    x["volume"] = np.log((1 + stock.volume) / (1 + stock.volume.rolling(20).mean()))
    z = price_features(index)
    down = z.d1 < 0
    beta = x.d1.rolling(60).cov(z.d1) / z.d1.rolling(60).var()
    neg = z.d1.where(down)
    beta_down = x.d1.where(down).rolling(60, min_periods=10).cov(neg) / neg.rolling(60, min_periods=10).var()
    if secondary is not None:
        growth = secondary.close.reindex(index.index)
        for h in (1, 5, 20):
            z[f"spread{h}"] = returns(growth, h) - z[f"d{h}"]
    z["beta"] = beta
    z["down_beta"] = beta_down
    z["corr"] = x.d1.rolling(60).corr(z.d1)
    z["down_exposure"] = beta_down * z.d1.clip(upper=0)
    z["residual"] = x.d20 - beta * z.d20
    z["stress"] = ((z.d1 <= CFG["shock_day"]) | (z.d5 <= CFG["shock_week"])).astype(float)
    z["stress_beta"] = z.stress * beta_down
    return x, z


def volatility(bars, index):
    vols = {}
    for prefix, price in [("own", bars.close.reindex(index.index)), ("bench", index.close)]:
        r = np.log(price).diff()
        for n in CFG["vol_windows"]:
            vols[f"{prefix}{n}"] = r.rolling(n).std()
    return pd.DataFrame(vols)


def labels(bars, index, h):
    stock = bars.reindex(index.index)
    close = stock.close
    end = close.shift(-h)
    valid = stock.segment == stock.segment.shift(-h)
    valid &= close.rolling(h+1).count().shift(-h).eq(h+1)
    valid &= index.segment == index.segment.shift(-h)
    return pd.DataFrame({
        f"end{h}": index.index.to_series().shift(-h).where(valid),
        f"rv{h}": np.log(close).diff().rolling(h).std().shift(-h).where(valid),
        f"up{h}": above(end, close).astype(float).where(valid),
        f"market{h}": (index.close.shift(-h) / index.close - 1).where(valid),
        f"return{h}": (end / close - 1).where(valid),
    })


def cached_states(symbol, bars):
    with np.load(cache_path(symbol, bars)) as a:
        return pd.DatetimeIndex(a["dates"]), a["values"]


def panel(market, blind=True):
    cfg = CFG["markets"][market]
    name = cfg["index"]
    index = series(name, market)
    dates, values = cached_states(name, index)
    secondary = series(cfg["secondary"], market) if "secondary" in cfg else None
    if blind:
        index = index.loc[index.index < CFG["holdout"]]
    frames, states = [], []
    for s in cfg["symbols"]:
        bars = series(s, market)
        days, vec = cached_states(s, bars)
        x, z = features(bars, index, secondary)
        f = pd.concat([x.add_prefix("x_"), z.add_prefix("z_"), volatility(bars, index)], axis=1)
        f = f.replace([np.inf, -np.inf], np.nan).dropna()
        f = f.loc[f.index.intersection(days).intersection(dates)]
        for h in CFG["horizons"]:
            f = f.join(labels(bars, index, h))
        frames.append(f.assign(symbol=s, pos=dates.get_indexer(f.index), day=index.index.get_indexer(f.index)))
        states.append(vec[days.get_indexer(f.index)])
    return pd.concat(frames).rename_axis("date").reset_index(), np.concatenate(states), values
