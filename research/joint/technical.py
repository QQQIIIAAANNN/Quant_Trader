"""單一技術模型，20 日收盤強弱與三期方向。各折只見更早且已到期的評分。"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from quant_trader.config import CONFIG_DIR, load_yaml
from research.indexed.encode import CFG
from research.indexed.train import digest, training_rows
from research.joint.inputs import H, OUT, SPEC, panel
from research.joint.network import REMOVE, fit, group
from research.joint.run import calibration, forecast, restore

SETTINGS = load_yaml(CONFIG_DIR / "technical.yaml")
DEST = OUT / "technical"
PRIMARY = CFG["primary"]
KEY = ["market", "date"]
FIELDS = ["market", "symbol", "date", "start", "end", "is_index", "horizon", "up", "ret",
          "prior", "base", "full", "rank_base", "rank_full"]


def cross_section(frame):
    stocks = frame.loc[frame.is_index.eq(0) & frame.horizon.eq(PRIMARY) & frame.ret.notna()]
    n = stocks.groupby(KEY).ret.transform("size")
    return stocks[n >= SETTINGS["min_stocks"]]


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


def contributions(frame):
    """加法頭移除單組前後的 logit 差就是該組貢獻，無需多個模型。"""
    full = logit(frame.rank_full)
    return np.column_stack([full - logit(frame["rank_no_" + key]) for key in REMOVE])


def moments(frame):
    """每個市場及日期等權。sigmoid 在中點的斜率為 1/4。"""
    f = cross_section(frame)
    if f.empty:
        raise ValueError("無完整橫斷面")
    g = f.groupby(KEY)
    n = g.ret.transform("size")
    percentile = (g.ret.rank() - .5) / n
    parts = pd.DataFrame(contributions(f) / 4, index=f.index)
    parts["error"] = percentile - logit(f.rank_base) / 4
    centered = parts - parts.groupby([f.market, f.date]).transform("mean")
    # 每個市場內先按日期等權，避免上市股票數決定權重。
    weight = 1 / (n * f.groupby("market").date.transform("nunique") * f.market.nunique())
    a = centered.to_numpy()
    return (a.T * weight.to_numpy()) @ a


def gates(history):
    """有界嶺迴歸。無歷史或無橫斷面變異的訊號保留量為零。"""
    count = len(REMOVE)
    w = np.zeros(count)
    if history:
        m = np.mean(history, axis=0)
        gram, rhs = m[:-1, :-1], m[:-1, -1]
        diag = gram.diagonal().copy()
        gram = gram + np.diag(diag * SETTINGS["penalty"])
        for _ in range(200):
            previous = w.copy()
            for j in np.flatnonzero(diag > 1e-12):
                w[j] = np.clip(w[j] + (rhs[j] - gram[j] @ w) / gram[j, j], 0., 1.)
            if np.max(np.abs(w - previous)) < 1e-9:
                break
        else:
            raise ValueError("權重未收斂")
    return dict(zip(REMOVE, w.tolist()))


def weighted(frame, weights, shrink):
    result = frame[FIELDS].copy()
    rank = logit(frame.rank_base) + contributions(frame) @ np.array([weights[k] for k in REMOVE])
    result["strength"] = 1 / (1 + np.exp(-rank))
    result.loc[result.is_index.eq(1), ["rank_full", "rank_base", "strength"]] = np.nan
    ratio = frame.horizon.map(dict(zip(H, shrink.tolist())))
    result["probability"] = frame.prior + ratio * (frame.full - frame.prior)
    return result


def apply_gates(net, columns, weights):
    # 直接併入唯一輸出層最後一列，方向與基礎量價係數不動。
    with torch.no_grad():
        net.linear.weight[-1].mul_(torch.tensor([weights.get(group(k), 1.) for k in columns]))


def settled(frame, start, stop):
    valid = (frame.date >= start) & (frame.date < stop) & (frame.end < stop) & (frame.end > frame.date)
    return frame.loc[valid & frame.up.notna() & frame.ret.notna()].copy()


def train():
    DEST.mkdir(parents=True, exist_ok=True)
    data = panel(blind=True)
    frame = data[0]
    # 不採用交易時點或成交價格定義目標。
    frame["relative_target"] = frame[f"return{PRIMARY}"]
    steps = [*CFG["folds"], CFG["holdout"]]
    records, stats, past, log = [], [], [], []
    for j, start in enumerate(steps):
        rows = training_rows(frame, start)
        weights = gates(stats)
        shrink = calibration(pd.concat(past, ignore_index=True)) if past else torch.zeros(len(H))
        last = frame.iloc[rows][f"end{max(H)}"].max()
        log.append(dict(start=start, last=str(last.date()), samples=len(rows), history=j,
                        **weights, **{"p"+str(h): v for h, v in zip(H, shrink.tolist())}))
        print(log[-1], flush=True)
        net, params = fit(data, rows)
        if start == CFG["holdout"]:
            break
        stop = steps[j + 1]
        f = settled(forecast(data, net, params, start, stop), start, stop)
        records.append(weighted(f, weights, shrink))
        stats.append(moments(f))
        past.append(f[["start", "market", "is_index", "horizon", "prior", "full", "up"]])
    params["shrink"] = shrink
    # 僅供配對驗收的未縮減係數。推論只載入已加權的 joint.pt。
    np.save(DEST / "unscaled.npy", net.linear.weight[-1].detach().numpy())
    apply_gates(net, params["columns"], weights)
    model = DEST / "joint.pt"
    torch.save(dict(inputs=params, weights=net.state_dict(), base=CFG, spec=SPEC,
                    technical=SETTINGS, gates=weights), model)
    pd.concat(records, ignore_index=True).to_parquet(DEST / "validation.parquet", index=False)
    pd.DataFrame(log).to_csv(DEST / "weights.csv", index=False)
    lock = dict(unscaled=digest(DEST / "unscaled.npy"), sha256=digest(model), history=digest(DEST / "validation.parquet"),
                weights=digest(DEST / "weights.csv"), target="close", horizon=PRIMARY)
    (DEST / "lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")


def test():
    lock_file = DEST / "lock.json"
    lock = json.loads(lock_file.read_text(encoding="utf-8"))
    net, params = restore(DEST, technical=SETTINGS)
    end = pd.Timestamp(CFG["end"]) + pd.Timedelta(days=1)
    if digest(DEST / "unscaled.npy") != lock["unscaled"]:
        raise ValueError("未縮減對照與模型不符")
    data = panel(blind=False)
    f = forecast(data, net, params, CFG["holdout"], end, test=True)
    output = f[FIELDS].rename(columns={"rank_full": "strength", "full": "probability"}).copy()
    output.loc[output.is_index.eq(1), ["rank_base", "strength"]] = np.nan
    # 保持所有訓練標籤、共享參數和日期相同，只還原排名的附加特徵係數。
    with torch.no_grad():
        net.linear.weight[-1].copy_(torch.from_numpy(np.load(DEST / "unscaled.npy")))
    raw = forecast(data, net, params, CFG["holdout"], end, test=True)
    output["rank_full"] = raw.rank_full.where(raw.is_index.eq(0))
    path = DEST / "test.parquet"
    output.drop(columns="base").to_parquet(path, index=False)
    lock["test"] = digest(path)
    lock_file.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    current = output[output.date.eq(CFG["end"]) & output.horizon.eq(PRIMARY)].copy()
    current["percentile"] = current.groupby("market").strength.rank(pct=True)
    current[["market", "symbol", "date", "probability", "strength", "percentile"]].to_csv(
        DEST / "latest.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["train", "test"])
    (train if parser.parse_args().phase == "train" else test)()
