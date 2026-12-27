"""各版本在同一批樣本上的 K 線與趨勢預測精準度；每段期間的模型只看過該段之前的資料。

    python -m quant_trader.forecast.evaluate features
    python -m quant_trader.forecast.evaluate features --before quotes     # 較早執行時的成績
    python -m quant_trader.forecast.evaluate features --funds             # ETF，而不是主要股票
    python -m quant_trader.forecast.evaluate features adapted --periods 2022
    python -m quant_trader.forecast.evaluate features generative --periods 2022 --step 10   # 抽樣版本較慢，減少日期

K 線：分位數損失與中位數誤差相對「歷史波動基準」的改善、80% 區間涵蓋率。台股的預測和預測指令一樣，先調整到能成交的價位。
開盤後的版本另外和「開盤價加歷史波動」比較，才看得出模型在已知的跳空之外有多少貢獻。
趨勢：上漲與相對強弱機率的 AUC、上漲機率的 Brier 改善、漲跌命中率（全部與信心最高一成），
與每日同市場排序相關（Rank IC）。
差異的 95% 區間以日期區塊重抽，因為同日股票與相鄰日期的結果高度相關。
"""

import argparse

import numpy as np
import pandas as pd
import torch

from quant_trader.config import FORECAST as CFG
from quant_trader.forecast.features import STAGES
from quant_trader.forecast.network import TAUS, pinball
from quant_trader.forecast.panel import CLOSES, FLAT, HORIZONS, OUT, TARGETS
from quant_trader.forecast.prices import tradable
from quant_trader.forecast.train import REPORTS, baseline, create, load_store, restore, settings

BLOCK = 20  # 交易日；和最長的預測天數相同
DRAWS = 1000
MARKETS = list(CFG["markets"])
GROUPS = {
    "下一根": [i for i, (d, _) in enumerate(TARGETS) if d == 1],
    "五根": [i for i, (d, _) in enumerate(TARGETS) if d <= CFG["bars"]],
    "20日收盤": [len(TARGETS) - 1],
}


def losses(quantiles, y):
    """每筆樣本、每組目標的分位數損失與中位數絕對誤差；沒有到期的目標不計。"""
    kinds = dict(
        損失=pinball(torch.as_tensor(quantiles), torch.as_tensor(y)).mean(-1).numpy(),
        誤差=np.abs(y - quantiles[..., TAUS.index(0.5)]),
    )
    return pd.DataFrame({f"{g}_{k}": pd.DataFrame(v[:, i]).mean(axis=1) for k, v in kinds.items() for g, i in GROUPS.items()})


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
    """每日序列平均的區塊重抽 95% 區間；每 step 個日期取一天時，區塊筆數等比例縮短。日期不到兩個區塊時無法估計。"""
    values, block = np.asarray(daily, dtype=float), max(1, round(BLOCK / step))
    if len(values) < 2 * block:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(values), (DRAWS, int(np.ceil(len(values) / block))))
    index = ((starts[:, :, None] + np.arange(block)) % len(values)).reshape(DRAWS, -1)[:, : len(values)]
    return np.percentile(values[index].mean(axis=1), [2.5, 97.5])


def confident_hits(chance, up, share=0.1):
    """最有把握的一成樣本中，漲跌方向猜對的比例。"""
    sure = np.abs(chance - 0.5)
    pick = sure >= np.quantile(sure, 1 - share)
    return ((chance > 0.5) == up)[pick].mean()


def score(day, y, trend, quantiles, chance, base, prior, step):
    """單一市場、單一版本的各項指標。"""
    row = (1 - losses(quantiles, y).mean() / losses(np.broadcast_to(base, quantiles.shape), y).mean()).to_dict()
    low, high, due = quantiles[..., TAUS.index(0.1)], quantiles[..., TAUS.index(0.9)], np.isfinite(y)
    row["80%涵蓋"] = ((y >= low - FLAT) & (y <= high + FLAT))[due].mean()  # 價格剛好在邊界上也算
    for k, h in enumerate(HORIZONS):
        due = np.isfinite(trend[:, k])
        if not due.any():
            continue
        up, guess = trend[due, k] == 1, chance[due, k]
        row[f"上漲AUC{h}"] = auc(guess, up)
        row[f"上漲Brier{h}"] = 1 - ((guess - up) ** 2).mean() / ((prior[k] - up) ** 2).mean()
        row[f"命中{h}"] = ((guess > 0.5) == up).mean()
        row[f"一律猜同邊{h}"] = max(up.mean(), 1 - up.mean())
        row[f"高信心命中{h}"] = confident_hits(guess, up)
        strong = k + len(HORIZONS)
        row[f"強弱AUC{h}"] = auc(chance[due, strong], trend[due, strong] == 1)
        ic = daily_ic(day[due], chance[due, strong], y[due, CLOSES[k]])
        low, high = interval(ic, step)
        row[f"IC{h}"] = ic.mean()
        row[f"IC{h}區間"] = f"{low:+.3f}～{high:+.3f}"
    return row


def compare(day, y, first, second, step):
    """second 相對 first 的損失改善比例與區間；正值代表 second 較準。"""
    a, b = losses(first[0], y), losses(second[0], y)
    out = {}
    for key, gap in ((a - b).groupby(day).mean() / a.mean()).items():
        low, high = interval(gap.dropna(), step)
        out[key] = f"{gap.mean():+.2%}（{low:+.2%}～{high:+.2%}）"
    return out


def adjusted(output, store, rows):
    """模型的輸出調整到能成交的價位。"""
    quantiles, chance = output
    return tradable(quantiles, store.price[rows], store.vol[rows], store.day[rows]), chance


def predictions(run, period, store, rows, name):
    """讀取已存的模型輸出；權重或樣本較新時重算。"""
    folder = REPORTS / run / period
    path = folder / f"{name}.npz"
    if not path.exists() or path.stat().st_mtime < max(f.stat().st_mtime for f in (folder / "model.pt", *OUT.glob("*.npz"))):
        quantiles, chance = restore(run, period).to(store.device).predict(store, rows)
        np.savez(path, quantiles=quantiles, chance=chance)
    saved = np.load(path)
    return adjusted((saved["quantiles"], saved["chance"]), store, rows)


def evaluate(period, runs, store, step, name, pool="core"):
    """單一期間的指標表，與各版本相對第一個版本的差異。name：預測存檔的名稱；pool：評估哪些樣本。"""
    dates = CFG["periods"][period]
    base, prior = baseline(store, store.before(dates["train"], pool))
    rows = store.thin(store.between(*dates["check"], pool), step)
    output = {run: predictions(run, period, store, rows, name) for run in runs}
    table, gaps = {}, {}
    for m, market in enumerate(MARKETS):
        pick = store.market[rows] == m
        part = rows[pick]
        day, y = store.day[part], store.y[part]
        results = {run: tuple(o[pick] for o in out) for run, out in output.items()}
        for run, (q, up) in results.items():
            table[market, run] = score(day, y, store.trend[part], q, up, base[m], prior[m], step)
        for run in runs[1:]:
            gaps[market, f"{run} 對 {runs[0]}"] = compare(day, y, results[runs[0]], results[run], step)
        for run in runs:
            if settings(run)["opened"]:
                start = adjusted(create(run, period, store).predict(store, part), store, part)
                gaps[market, f"{run} 對 開盤價加歷史波動"] = compare(day, y, start, results[run], step)
        print(period, market, "樣本", len(part), "日期", len(np.unique(day)))
    return pd.DataFrame(table).T, pd.DataFrame(gaps)


def show(table):
    print(table.T.to_string(float_format=lambda v: f"{v:.4f}"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", choices=list(CFG["runs"]))
    parser.add_argument("--periods", nargs="+", choices=list(CFG["periods"]), default=list(CFG["periods"]))
    parser.add_argument("--step", type=int, default=1, help="每幾個日期取一天")
    parser.add_argument("--before", choices=["quotes", *STAGES], help="較早執行：還沒有報價、早開盤的市場還沒開盤、其他市場還沒收盤")
    parser.add_argument("--funds", action="store_true", help="評估 ETF，而不是主要股票")
    args = parser.parse_args()
    store = load_store("cuda" if torch.cuda.is_available() else "cpu")
    if args.before:
        store.rewind(args.before)
    pool = "funds" if args.funds else "core"
    name, tables = f"{'funds_' if args.funds else ''}{args.before or 'check'}_{args.step}", {}
    for period in args.periods:
        tables[period], gaps = evaluate(period, args.runs, store, args.step, name, pool)
        tables[period].to_csv(REPORTS / f"{period}_{name}.csv", encoding="utf-8-sig")
        show(tables[period])
        if len(gaps):
            print(gaps.to_string())
    if len(tables) > 1:
        whole = pd.concat(tables).apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
        print("各段平均")
        show(whole.groupby(level=[1, 2]).mean())


if __name__ == "__main__":
    main()
