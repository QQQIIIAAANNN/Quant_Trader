"""共同交易日配對比較，重疊的預測不當作獨立試驗。"""
import numpy as np
import pandas as pd

from research.indexed.encode import CFG, OUT
from research.indexed.adapter import qlike

METHODS = ["always", "prior", "price", "macro", "frozen", "stock", "indexed"]


def metrics(frame, method):
    y = frame.up.to_numpy()
    p = np.ones(len(y)) if method == "always" else frame[method].to_numpy()
    hit = (p >= .5) == y
    falling = frame.ret.to_numpy() < -1e-5
    recall = [(p[y == label] >= .5).mean() for label in [0, 1]] if np.unique(y).size == 2 else [np.nan]*2
    positive, negative = int(y.sum()), int(len(y)-y.sum())
    ranks = pd.Series(p).rank().to_numpy()
    auc = ((ranks[y == 1].sum() - positive * (positive + 1) / 2)
           / (positive * negative)) if positive * negative else np.nan
    return dict(method=method, auc=auc, n=len(y), days=frame.date.nunique(), up=y.mean(), hit=hit.mean(),
                mean_p=p.mean(), brier=np.mean((p-y)**2), balanced=(1 - recall[0] + recall[1])/2,
                predict_down=(p < .5).mean(), fall=falling.mean(),
                fall_recall=(p[falling] < .5).mean() if falling.any() else np.nan)


def interval(frame, horizon):
    """同日股票一起抽、整段連續交易日抽樣，估計相對個股版的誤差與命中差。"""
    changes = pd.DataFrame({
        "count": np.ones(len(frame)),
        "hit": ((frame.indexed >= .5) == frame.up).astype(int) - ((frame.stock >= .5) == frame.up).astype(int),
        "brier": (frame.indexed-frame.up)**2 - (frame.stock-frame.up)**2,
        "date": frame.date,
    }).groupby("date").sum().to_numpy()
    rng = np.random.default_rng(CFG["seed"])
    n = len(changes)
    count = (n + horizon - 1) // horizon
    starts = rng.integers(n, size=(2000, count))
    ends = starts + horizon
    sums = np.vstack([np.zeros(3), np.vstack([changes, changes]).cumsum(axis=0)])
    sample = (sums[ends] - sums[starts]).sum(axis=1)
    lower, upper = np.quantile(sample[:, 1:] / sample[:, :1], [.025, .975], axis=0)
    return dict(hit_lo=lower[0], hit_hi=upper[0], brier_lo=lower[1], brier_hi=upper[1])


def evaluate():
    summary, comparisons, annual, recent, risks = [], [], [], [], []
    for market in CFG["markets"]:
        for phase in ("validation", "test"):
            table = pd.read_parquet(OUT / f"{market}_{phase}.parquet")
            if phase == "test":
                recent.append(table.loc[table.date == CFG["end"]].assign(market=market))
                table.to_csv(OUT / f"{market}_forecasts.csv", index=False)
            for h, group in table.dropna(subset=["up"]).groupby("horizon"):
                info = dict(market=market, phase=phase, horizon=h)
                selections = {
                    "all": group,
                    "known_shock": group[group.stress == 1],
                    "future_drop": group[group.index_ret <= CFG["future_drop"]],
                    "nonoverlap": group[(group.day - group.day.min()) % h == 0],
                }
                for section, part in selections.items():
                    if not part.empty:
                        for key in ["hv", "v_stock", "v_indexed"]:
                            risks.append(dict(**info, section=section, method=key, n=len(part),
                                              actual=part.rv.mean(), forecast=part[key].mean(),
                                              mae=(part[key]-part.rv).abs().mean(),
                                              qlike=qlike(part.rv, part[key]).mean()))
                        for method in METHODS:
                            summary.append(dict(**info, section=section, **metrics(part, method)))
                comparisons.append(dict(**info, **interval(group, int(h))))
                for year, part in group.groupby(group.date.dt.year):
                    for method in METHODS:
                        annual.append(dict(**info, year=year, **metrics(part, method)))
    for name, rows in [("summary", summary), ("paired", comparisons), ("annual", annual), ("risk", risks)]:
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    fields = ["market", "symbol", "date", "horizon", "stress", "prior", "stock", "indexed", "hv", "v_stock", "v_indexed"]
    pd.concat(recent)[fields].to_csv(OUT / "latest.csv", index=False)


if __name__ == "__main__":
    evaluate()
