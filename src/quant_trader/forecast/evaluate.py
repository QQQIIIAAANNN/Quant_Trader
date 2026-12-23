"""各版本在同一批樣本上的 K 線與趨勢預測精準度。

    python -m quant_trader.forecast.evaluate val features frozen tuned
    python -m quant_trader.forecast.evaluate val features zeroshot --step 10   # 抽樣版本較慢，減少日期
    python -m quant_trader.forecast.evaluate val features adapted+adapted_2    # 以 + 連接的版本取平均

K 線：分位數損失與中位數誤差相對「歷史波動基準」的改善、80% 區間涵蓋率。
趨勢：上漲與相對強弱機率的 AUC、上漲機率的 Brier 改善、信心最高一成樣本的漲跌命中率，
與每日同市場排序相關（Rank IC）。
差異的 95% 區間以日期區塊重抽，因為同日股票與相鄰日期的結果高度相關。
"""

import argparse

import numpy as np
import pandas as pd
import torch

from quant_trader.config import FORECAST as CFG
from quant_trader.forecast.network import TAUS, pinball
from quant_trader.forecast.panel import CLOSES, HORIZONS, OUT, TARGETS
from quant_trader.forecast.train import REPORTS, baseline, load_store, restore

BLOCK = 20  # 交易日；和最長的預測天數相同
DRAWS = 1000
MARKETS = list(CFG["markets"])
GROUPS = {
    "下一根": [i for i, (d, _) in enumerate(TARGETS) if d == 1],
    "五根": [i for i, (d, _) in enumerate(TARGETS) if d <= CFG["bars"]],
    "20日收盤": [len(TARGETS) - 1],
}


def losses(quantiles, y):
    """每筆樣本、每組目標的分位數損失，與中位數絕對誤差。"""
    q = pinball(torch.as_tensor(quantiles), torch.as_tensor(y)).mean(-1).numpy()
    mid = np.abs(y - quantiles[..., TAUS.index(0.5)])
    return {f"{g}_損失": q[:, i].mean(axis=1) for g, i in GROUPS.items()} | {
        f"{g}_誤差": mid[:, i].mean(axis=1) for g, i in GROUPS.items()
    }


def auc(score, up):
    rank = pd.Series(score).rank().to_numpy()
    n1 = up.sum()
    n0 = len(up) - n1
    return (rank[up].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def daily_ic(day, score, target):
    frame = pd.DataFrame(dict(day=day, a=score, b=target))
    ranks = frame.groupby("day")[["a", "b"]].rank()
    return ranks.groupby(frame.day).apply(lambda g: g.a.corr(g.b)).dropna()


def interval(daily, step, seed=0):
    """每日序列平均的區塊重抽 95% 區間；每 step 個日期取一天時，區塊筆數等比例縮短。"""
    values, block = np.asarray(daily, dtype=float), max(1, round(BLOCK / step))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(values), (DRAWS, int(np.ceil(len(values) / block))))
    index = ((starts[:, :, None] + np.arange(block)) % len(values)).reshape(DRAWS, -1)[:, : len(values)]
    return np.percentile(values[index].mean(axis=1), [2.5, 97.5])


def confident_hits(chance, up, share=0.1):
    """最有把握的一成樣本中，漲跌方向猜對的比例。"""
    sure = np.abs(chance - 0.5)
    pick = sure >= np.quantile(sure, 1 - share)
    return ((chance > 0.5) == up)[pick].mean()


def score(name, day, y, trend, quantiles, chance, base, prior, step):
    """單一市場、單一版本的一列結果。"""
    row = dict(版本=name)
    ours, reference = losses(quantiles, y), losses(np.broadcast_to(base, quantiles.shape), y)
    for key in ours:
        row[key] = 1 - ours[key].mean() / reference[key].mean()
    low, high = quantiles[..., TAUS.index(0.1)], quantiles[..., TAUS.index(0.9)]
    row["80%涵蓋"] = ((y >= low) & (y <= high)).mean()
    for k, h in enumerate(HORIZONS):
        real, guess = trend[:, k], chance[:, k]
        row[f"上漲AUC{h}"] = auc(guess, real)
        row[f"上漲Brier{h}"] = 1 - ((guess - real) ** 2).mean() / ((prior[k] - real) ** 2).mean()
        row[f"高信心命中{h}"] = confident_hits(guess, real)
        k += len(HORIZONS)
        row[f"強弱AUC{h}"] = auc(chance[:, k], trend[:, k])
        ic = daily_ic(day, chance[:, k], y[:, CLOSES[k - len(HORIZONS)]])
        low, high = interval(ic, step)
        row[f"IC{h}"] = ic.mean()
        row[f"IC{h}區間"] = f"{low:+.3f}～{high:+.3f}"
    return row


def compare(day, y, first, second, step):
    """second 相對 first 的損失改善比例與區間；正值代表 second 較準。"""
    a, b = losses(first[0], y), losses(second[0], y)
    out = {}
    for key in a:
        gap = pd.Series(a[key] - b[key]).groupby(day).mean() / a[key].mean()
        low, high = interval(gap, step)
        out[key] = f"{gap.mean():+.2%}（{low:+.2%}～{high:+.2%}）"
    return out


def predictions(run, store, rows, name):
    """讀取已存的預測；權重或樣本較新時重算。"""
    best, path = REPORTS / run / "best.pt", REPORTS / run / f"{name}.npz"
    if not path.exists() or path.stat().st_mtime < max(f.stat().st_mtime for f in (best, *OUT.glob("*.npz"))):
        quantiles, chance = restore(run).to(store.device).predict(store, rows)
        np.savez(path, quantiles=quantiles, chance=chance)
    saved = np.load(path)
    return saved["quantiles"], saved["chance"]


def blend(runs, store, rows, name):
    """以 + 連接的版本，分位數與機率取平均。"""
    parts = [predictions(run, store, rows, name) for run in runs.split("+")]
    return tuple(np.mean(p, axis=0) for p in zip(*parts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["val", "test"])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--step", type=int, default=1, help="每幾個日期取一天")
    args = parser.parse_args()
    store, name = load_store("cuda" if torch.cuda.is_available() else "cpu"), f"{args.split}_{args.step}"
    base, prior = baseline(store, store.split("train"))
    rows = store.thin(store.split(args.split), args.step)
    output = {run: blend(run, store, rows, name) for run in args.runs}
    tables, gaps = [], []
    for m, market in enumerate(MARKETS):
        pick = store.market[rows] == m
        part = rows[pick]
        day, y = store.day[part], store.y[part]
        results = {run: tuple(o[pick] for o in out) for run, out in output.items()}
        for run, (q, up) in results.items():
            tables.append(dict(市場=market) | score(run, day, y, store.trend[part], q, up, base[m], prior[m], args.step))
        for run in args.runs[1:]:
            pair = compare(day, y, results[args.runs[0]], results[run], args.step)
            gaps.append(dict(市場=market, 比較=f"{run} 對 {args.runs[0]}") | pair)
        print(market, "樣本", len(part), "日期", len(np.unique(day)))
    table = pd.DataFrame(tables).set_index(["市場", "版本"])
    table.to_csv(REPORTS / f"{name}.csv", encoding="utf-8-sig")
    print(table.T.to_string(float_format=lambda v: f"{v:.4f}"))
    if gaps:
        print(pd.DataFrame(gaps).set_index(["市場", "比較"]).T.to_string())


if __name__ == "__main__":
    main()
