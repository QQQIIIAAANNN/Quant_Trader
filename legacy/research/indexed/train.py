"""先 train 鎖定模型和設定，再 test 對最近一年推論。"""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from research.indexed.encode import CFG, ROOT, OUT
from research.indexed.adapter import Direction, apply, design, learn, ridge, scores, vol_design, qlike
from research.indexed.panel import panel

H = CFG["horizons"]


def training_rows(frame, cutoff):
    end = frame[f"end{max(H)}"]
    valid = end.lt(cutoff) & frame.day.mod(CFG["stride"]).eq(0)
    return np.flatnonzero(valid)


def matrices(frame, stock, index, rows, models):
    f = frame.iloc[rows]
    x, z = [f.filter(regex="^" + p).to_numpy() for p in ("x_", "z_")]
    pos, back = np.unique(f.pos.to_numpy(), return_inverse=True)
    stock_vec = stock[rows]
    ix = index[pos]
    observed = design(x, z, scores(models["adapted"], stock_vec), scores(models["adapted"], ix)[back])
    observed["macro"] = np.column_stack([x, z])
    observed["frozen"] = design(x, z, scores(models["frozen"], stock_vec),
                                scores(models["frozen"], ix)[back])["indexed"]
    observed.update(vol_design(f, observed))
    return observed


def fit(data, start):
    frame, stock, index = data
    rows = training_rows(frame, start)
    y = frame.iloc[rows][[f"up{h}" for h in H]].to_numpy()
    norm = torch.from_numpy(np.load(ROOT / "hidden/norm.npy"))
    models = {k: learn(norm, stock[rows], y, k == "adapted") for k in ("adapted", "frozen")}
    inputs = matrices(frame, stock, index, rows, models)
    rv = frame.iloc[rows][[f"rv{h}" for h in H]].to_numpy()
    log_rms = np.log(np.maximum(rv, 1e-5))
    fits = {k: [ridge(x, log_rms if k.startswith("v_") else y, p) for p in CFG["penalties"]] for k, x in inputs.items()}
    meta = dict(n=len(rows), latest=str(frame.iloc[rows][f"end{max(H)}"].max().date()))
    print(start, meta, flush=True)
    return models, fits, meta


def infer(data, models, fits, start, stop, selected=None):
    f, stock, index = data
    rows = np.flatnonzero((f.date >= start) & (f.date < stop))
    x = matrices(f, stock, index, rows, models)
    forecast = {k: np.stack([apply(p, x[k], k.startswith("v_")) for p in fits[k]]) for k in x}
    records = []
    for i, h in enumerate(H):
        fields = ["symbol", "date", "day", "z_stress", "own20", f"rv{h}", f"end{h}", f"up{h}", f"return{h}", f"market{h}"]
        part = f.iloc[rows][fields].copy()
        part.columns = ["symbol", "date", "day", "stress", "hv", "rv", "end", "up", "ret", "index_ret"]
        part["horizon"] = h
        part["start"] = start
        part["prior"] = fits["stock"][0]["prior"][i].item()
        for k, values in forecast.items():
            if selected is None:
                for j, pred in enumerate(values):
                    part[f"{k}_{j}"] = pred[:, i]
            else:
                part[k] = values[selected[k][str(h)], :, i]
        # 評分只採當段內已結算的標籤，測試期間未到期的預測另存。
        if selected is None:
            part = part[part.end < stop]
        records.append(part)
    return pd.concat(records, ignore_index=True)


def select(validation, methods):
    choice = {}
    for method in methods:
        choice[method] = {}
        for h, f in validation.groupby("horizon"):
            cols = [f"{method}_{j}" for j in range(len(CFG["penalties"]))]
            error = f[cols].sub(f.up, axis=0).pow(2)
            if method.startswith("v_"):
                error = pd.DataFrame({c: qlike(f.rv, f[c]) for c in cols})
            # 五個年代等權，不能由上市檔數多的後期決定。
            best = int(error.groupby(f.start).mean().mean().to_numpy().argmin())
            choice[method][str(h)] = best
            validation.loc[f.index, method] = f[cols[best]]
    return choice


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(market):
    data = panel(market, blind=True)
    folds = [*CFG["folds"], CFG["holdout"]]
    validation, details = [], {}
    for start, stop in zip(folds, folds[1:]):
        models, fits, details[start] = fit(data, start)
        validation.append(infer(data, models, fits, start, stop))
    results = pd.concat(validation, ignore_index=True)
    selected = select(results, fits)
    results.to_parquet(OUT / f"{market}_validation.parquet", index=False)
    models, fits, details[CFG["holdout"]] = fit(data, CFG["holdout"])
    state = {k: net.state_dict() for k, net in models.items()}
    path = OUT / f"{market}.pt"
    torch.save(dict(state=state, fits=fits, selected=selected, cfg=CFG, market=market), path)
    return dict(selected=selected, training=details, sha256=digest(path))


def restore(market):
    obj = torch.load(OUT / f"{market}.pt", weights_only=True, map_location="cpu")
    if obj["cfg"] != CFG or obj["market"] != market:
        raise ValueError("設定或市場與權重不一致")
    models = {}
    for name, state in obj["state"].items():
        norm = state["norm"]
        net = Direction(norm, len(norm) + state["down.weight"].size(1), name == "adapted")
        net.load_state_dict(state)
        models[name] = net.eval()
    return models, obj["fits"], obj["selected"]


def run_test(market, lock):
    if digest(OUT / f"{market}.pt") != lock["sha256"]:
        raise ValueError("模型與驗證鎖定版本不一致")
    models, fits, selected = restore(market)
    data = panel(market, blind=False)
    results = infer(data, models, fits, CFG["holdout"], pd.Timestamp(CFG["end"]) + pd.Timedelta(days=1), selected)
    results.to_parquet(OUT / f"{market}_test.parquet", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["train", "test"])
    phase = parser.parse_args().phase
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "lock.json"
    if phase == "train":
        log = {market: train(market) for market in CFG["markets"]}
        path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    else:
        log = json.loads(path.read_text(encoding="utf-8"))
        for market in CFG["markets"]:
            run_test(market, log[market])


if __name__ == "__main__":
    main()
