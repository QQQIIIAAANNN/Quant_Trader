"""純預測驗收。每日同市場排名相關、方向 Brier 與配對區塊區間。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.indexed.encode import series
from research.indexed.train import digest
from research.joint.technical import CFG, DEST, KEY, OUT, PRIMARY, SETTINGS, cross_section

ID = [*KEY, "symbol", "horizon"]
METHODS = ("legacy", "rank_base", "rank_full", "strength")


def paired(frame, legacy):
    """舊版只作基準。相同市場、日期、股票、期限必須能一一配對。"""
    before = legacy[ID + ["end", "ret", "rank_full"]].rename(
        columns={"end": "old_end", "ret": "old_ret", "rank_full": "legacy"})
    pairs = frame.merge(before, on=ID, how="left", validate="one_to_one")
    if not pairs.end.eq(pairs.old_end).all() or not np.allclose(pairs.ret, pairs.old_ret):
        raise ValueError("基準資料日期或報酬不一致")
    return pairs


def daily_ic(pairs):
    stocks = cross_section(pairs)
    rank_fields = [*METHODS, "ret"]
    if stocks[rank_fields].isna().any().any():
        raise ValueError("排名資料不齊")
    ranked = stocks.groupby(KEY)[rank_fields].rank(method="average")
    grouped = ranked.groupby([stocks.market, stocks.date])
    centered = ranked - grouped.transform("mean")
    # 所有預測同分時視為無排序能力，保留當日。所有真值同分則不評。
    unit = centered / grouped.transform("std").replace(0, np.nan)
    daily = unit[list(METHODS)].fillna(0).mul(unit.ret, axis=0).groupby([stocks.market, stocks.date])
    count = grouped.size()
    ic = daily.sum(min_count=1).div(count-1, axis=0).dropna()
    ic["n"] = count
    ic["start"] = stocks.groupby(KEY).start.first()
    index = pairs.loc[pairs.is_index.eq(1) & pairs.horizon.eq(PRIMARY)].set_index(KEY)
    ic["index_return"] = index.ret
    return ic.reset_index().sort_values(KEY)


def interval(delta):
    """配對抽樣，同日所有股票只算一筆。過短不報區間。"""
    values = np.asarray(delta, dtype=float)
    length, size = SETTINGS["block_days"], len(values)
    if size < length * 2:
        return np.nan, np.nan
    rng = np.random.default_rng(SETTINGS["seed"])
    # 循環區塊讓首尾每一天被抽到的機率相同。
    blocks, extra = divmod(size, length)
    prefix = np.r_[0., np.cumsum(np.r_[values, values[:length]])]
    left = rng.integers(0, size, size=(SETTINGS["draws"], blocks+1))
    total = (prefix[left[:, :-1]+length] - prefix[left[:, :-1]]).sum(axis=1)
    total += prefix[left[:, -1]+extra] - prefix[left[:, -1]]
    return np.quantile(total / size, [.025, .975])


def regime(ic):
    """市場分組只看當時已知的指數，不使用預測期實現報酬。"""
    result = []
    for market, days in ic.groupby("market"):
        prices = series(CFG["markets"][market]["index"], market)
        trend = prices.close.pct_change(PRIMARY, fill_method=None).where(
            prices.segment.eq(prices.segment.shift(PRIMARY)))
        result.append(days.assign(trailing_index=days.date.map(trend)))
    return pd.concat(result, ignore_index=True)


def summarize(ic, phase):
    for market, series in ic.groupby("market"):
        for period, days in [("all", series), ("down", series[series.index_return < 0]),
                             ("weak", series[series.trailing_index < 0]),
                             ("firm", series[series.trailing_index >= 0]),
                             *series.groupby("start")]:
            if days.empty:
                continue
            info = dict(phase=phase, market=market, period=period, days=len(days),
                        **days[list(METHODS)].mean().to_dict())
            for k in METHODS[:-1]:
                delta = days.strength - days[k]
                info["delta_"+k] = delta.mean()
                if period == "all":
                    info["lo_"+k], info["hi_"+k] = interval(delta)
            yield info


def direction(frame, phase):
    for (market, main, horizon), f in frame.groupby(["market", "is_index", "horizon"]):
        loss = f[["prior", "probability"]].sub(f.up, axis=0).pow(2).groupby(f.date).mean()
        delta = loss.probability - loss.prior
        lo, hi = interval(delta)
        yield dict(phase=phase, market=market, role="index" if main else "stock", horizon=horizon,
                   days=len(loss), prior=loss.prior.mean(), brier=loss.probability.mean(),
                   delta=delta.mean(), lo=lo, hi=hi, up=f.up.groupby(f.date).mean().mean(),
                   hit=(f.probability.ge(.5) == f.up).groupby(f.date).mean().mean())


def evaluate():
    lock = json.loads((DEST / "lock.json").read_text(encoding="utf-8"))
    for name, key in [("joint.pt", "sha256"), ("validation.parquet", "history"),
                      ("weights.csv", "weights"), ("unscaled.npy", "unscaled")]:
        if digest(DEST / name) != lock[key]:
            raise ValueError("評估檔案與訓練批次不符")
    if digest(DEST / "test.parquet") != lock.get("test"):
        raise ValueError("測試批次不符")
    daily, summary, scores = [], [], []
    for phase in ("validation", "test"):
        f = pd.read_parquet(DEST / f"{phase}.parquet")
        legacy = pd.read_parquet(OUT / f"{phase}.parquet", columns=ID+["end", "ret", "rank_full"])
        f = f.dropna(subset=["up", "ret", "end"])
        ic = regime(daily_ic(paired(f, legacy)))
        daily.append(ic.assign(phase=phase))
        summary.extend(summarize(ic, phase))
        scores.extend(direction(f, phase))
    pd.concat(daily).to_csv(DEST / "daily.csv", index=False)
    pd.DataFrame(summary).to_csv(DEST / "accuracy.csv", index=False)
    pd.DataFrame(scores).to_csv(DEST / "direction.csv", index=False)


def render():
    data = {key: json.loads(pd.read_csv(DEST / f"{key}.csv").to_json(orient="records"))
            for key in ("weights", "accuracy", "direction")}
    template = Path(__file__).with_name("technical.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    (DEST / "index.html").write_text(template.replace("__PAYLOAD__", payload), encoding="utf-8")


if __name__ == "__main__":
    evaluate()
    render()
