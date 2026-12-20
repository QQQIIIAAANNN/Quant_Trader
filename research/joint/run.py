"""先做五段回放與機率縮減，再載入鎖定權重檢查最後一年。"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from research.indexed.encode import CFG
from research.indexed.train import digest, training_rows
from research.joint.inputs import H, OUT, SPEC, panel
from research.joint.network import Joint, fit, predict

CHECKPOINT = OUT / "joint.pt"


def forecast(data, net, params, start, stop, test=False):
    frame, stock, index = data
    mask = (frame.date >= start) & (frame.date < stop)
    f = frame.loc[mask]
    values = predict(net, params, f, stock[mask.to_numpy()], index)
    rows = []
    for i, h in enumerate(H):
        part = f[["market", "symbol", "date", "day", "is_index", f"end{h}", f"up{h}", f"return{h}"]].copy()
        part.columns = ["market", "symbol", "date", "day", "is_index", "end", "up", "ret"]
        part["horizon"] = h
        part["start"] = start
        inst = f.filter(regex="^local_(foreign|trust|dealer)").notna().all(axis=1)
        part["institutions"] = f.filter(regex="^total_").notna().all(axis=1) & (inst | f.is_index.eq(1))
        part["credit"] = f.filter(regex="^local_(margin|short)").notna().all(axis=1)
        for k, prob in values.items():
            if k.startswith("rank_"):
                if h == CFG["primary"]:
                    part[k] = prob
            else:
                part[k] = prob[:, i]
        rows.append(part if test else part[part.end < stop])
    return pd.concat(rows, ignore_index=True)


def calibration(validation):
    """每一期共用一個縮減係數。各折、市場、角色等權，不在測試年調門檻。"""
    weights = []
    for h in H:
        frame = validation[validation.horizon == h]
        delta = frame.full - frame.prior
        terms = frame.assign(num=delta*(frame.up-frame.prior), den=delta**2)
        avg = terms.groupby(["start", "market", "is_index"])[["num", "den"]].mean().mean()
        weights.append(float(np.clip(avg.num / max(avg.den, 1e-10), 0, 1)))
    return torch.tensor(weights)


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    data = panel(blind=True)
    frame = data[0]
    steps = [*CFG["folds"], CFG["holdout"]]
    validation, log = [], {}
    for j, start in enumerate(steps):
        rows = training_rows(frame, start)
        latest = frame.iloc[rows][f"end{max(H)}"].max()
        log[start] = dict(n=len(rows), last=str(latest.date()))
        print(start, log[start], flush=True)
        net, params = fit(data, rows)
        if j + 1 < len(steps):
            validation.append(forecast(data, net, params, start, steps[j+1], test=True))
    history = pd.concat(validation, ignore_index=True)
    history.to_parquet(OUT / "validation.parquet", index=False)
    # 產生月末組合時仍需分段最後一天的分數，校準則嚴格排除跨段結果。
    cut = dict(zip(steps[:-1], steps[1:]))
    params["shrink"] = calibration(history[history.end < pd.to_datetime(history.start.map(cut))])
    print("shrink", params["shrink"], flush=True)
    torch.save(dict(inputs=params, weights=net.state_dict(), base=CFG, spec=SPEC), CHECKPOINT)
    lock = dict(training=log, shrink=params["shrink"].tolist(), sha256=digest(CHECKPOINT))
    (OUT / "lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")


def restore(directory=OUT, *, technical=None):
    checkpoint = directory / "joint.pt"
    lock = json.loads((directory / "lock.json").read_text(encoding="utf-8"))
    if digest(checkpoint) != lock["sha256"]:
        raise ValueError("共用模型版本不符")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("technical") != technical or saved["base"] != CFG or saved["spec"] != SPEC:
        raise ValueError("共用模型設定不符")
    state = saved["weights"]
    norm = state["kronos.norm"]
    net = Joint(norm, len(norm)+state["kronos.down.weight"].size(1), len(saved["inputs"]["columns"]))
    net.load_state_dict(state)
    return net.eval(), saved["inputs"]


def test():
    net, params = restore()
    end = pd.Timestamp(CFG["end"]) + pd.Timedelta(days=1)
    result = forecast(panel(blind=False), net, params, CFG["holdout"], end, test=True)
    result.to_parquet(OUT / "test.parquet", index=False)
    result.to_csv(OUT / "predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["train", "test"])
    if parser.parse_args().phase == "train":
        train()
    else:
        test()
