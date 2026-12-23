"""訓練單一版本；以驗證期損失選最佳輪次並早停。

    python -m quant_trader.forecast.train tuned

版本定義在 config/forecast.yaml 的 runs。每輪結束存檔，中斷後重跑同一指令會接續。
輸出在 reports/forecast/{版本}/。
"""

import argparse
import json
import math
import time

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from quant_trader.config import FORECAST as CFG
from quant_trader.config import resolve_path
from quant_trader.forecast.generate import Generator
from quant_trader.forecast.network import TAUS, Forecaster, Store
from quant_trader.forecast.panel import OUT

REPORTS = resolve_path("reports/forecast")
WARMUP = 0.05
VAL_STEP = 5  # 訓練中每幾個日期取一天驗證


def load_store(device):
    return Store([dict(np.load(OUT / f"{m}.npz")) for m in CFG["markets"]], device)


def settings(run):
    return CFG["train"] | CFG["runs"][run]


def baseline(store, rows):
    """各市場樣本的目標分位數與趨勢標籤比例。"""
    base, prior = [], []
    for m in range(len(CFG["markets"])):
        part = rows[store.market[rows] == m]
        base.append(np.quantile(store.y[part], TAUS, axis=0).T)
        prior.append(store.trend[part].mean(axis=0))
    return np.stack(base), np.stack(prior)


def restore(run):
    """由存檔重建訓練好的模型，不需要訓練資料。"""
    s, state = settings(run), torch.load(REPORTS / run / "best.pt", map_location="cpu", weights_only=True)

    def stats(prefix=""):
        return [state[prefix + name] for name in ("base", "prior", "center", "scale")]

    if s["arm"] == "generative":
        model = Generator(s["model"])
    else:
        start = Forecaster("features", None, *stats("start.")) if "start.base" in state else None
        model = Forecaster(s["arm"], s["model"], *stats(), start, s["kline_only"])
    model.load_state_dict(state)
    return model


def create(run, store):
    """尚未訓練的模型。"""
    s = settings(run)
    if s["arm"] == "generative":
        return Generator(s["model"]).to(store.device)
    rows = store.split("train", s["pool"])
    x = store.x[rows]
    stats = (*baseline(store, rows), x.mean(axis=0), x.std(axis=0) + 1e-6)
    start = None if s["arm"] == "features" or s["kline_only"] else restore("features")
    model = Forecaster(s["arm"], s["model"], *stats, start, s["kline_only"], s["dropout"])
    if s["init"]:
        model.backbone.load_state_dict(restore(s["init"]).backbone.state_dict())
    return model.to(store.device)


def fit(run, store):
    s = settings(run)
    folder = REPORTS / run
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(s["seed"])
    model = create(run, store)
    rows, val = store.split("train", s["pool"]), store.thin(store.split("val"), VAL_STEP)
    anchors, allowed = store.anchors(rows, s["span"]), store.allow(rows)
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(s["ema"]))
    groups = model.groups(s["lr_head"], s["lr_backbone"])
    optimizer = torch.optim.AdamW(groups, weight_decay=s["weight_decay"], fused=store.device == "cuda")
    total = max(s["epochs"] * s["steps"], 1)

    def rate(step):
        return min((step + 1) / (WARMUP * total), 0.5 * (1 + math.cos(math.pi * min(step / total, 1))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    parts = dict(model=model, average=average, optimizer=optimizer, scheduler=scheduler)
    resume = folder / "last.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)  # 留在主記憶體，不佔顯示卡
        if state["settings"] != s:
            raise ValueError(f"{run} 的設定已變更，請換版本名稱，或先移走 {folder}")
        for name, part in parts.items():
            part.load_state_dict(state[name])
        history = state["history"]
    else:
        history = [dict(epoch=0) | model.validate(store, val, s)]
        torch.save(model.state_dict(), folder / "best.pt")
    print(run, "訓練樣本", len(rows), "視窗", len(anchors), "驗證樣本", len(val), history[-1], flush=True)
    for epoch in range(len(history), s["epochs"] + 1):
        best = min(history, key=lambda h: h["val"])
        if epoch - best["epoch"] > s["patience"]:
            break
        start, running = time.time(), 0.0
        order = np.random.default_rng(s["seed"] + epoch).choice(anchors, (s["steps"], s["batch"]))
        torch.manual_seed(s["seed"] + epoch)
        model.train()
        for chosen in order:
            loss = model.loss(store, chosen, allowed, s)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            average.update_parameters(model)
            running += loss.detach()
        record = dict(epoch=epoch, train=float(running) / s["steps"]) | average.module.validate(store, val, s)
        history.append(record)
        print({k: round(v, 5) for k, v in record.items()}, round(time.time() - start), "秒", flush=True)
        if record["val"] < best["val"]:
            torch.save(average.module.state_dict(), folder / "best.pt")
        state = {name: part.state_dict() for name, part in parts.items()}
        torch.save(state | dict(history=history, settings=s), resume)
    (folder / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", choices=list(CFG["runs"]))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    store = load_store("cuda" if torch.cuda.is_available() else "cpu")
    for run in args.runs:
        fit(run, store)


if __name__ == "__main__":
    main()
