"""訓練預測模型；各版本與各段期間定義在 config/forecast.yaml 的 runs 與 periods。

    python -m quant_trader.forecast.train features                     # 每段期間各訓練一次
    python -m quant_trader.forecast.train generative adapted --periods 2022

輪數固定，不用檢查期的結果挑輪次；每輪以同一把尺記錄訓練樣本與檢查期的損失，第 0 輪是只用歷史波動推估，
開盤後的版本則是開盤價加歷史波動，才不會把已知的跳空算成進步。
每輪結束存檔，中斷後重跑同一指令會接續。輸出在 reports/forecast/{版本}/{期間}/。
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
from quant_trader.forecast.features import EARLIER, LEFT, OPENED, OPENING, QUOTES
from quant_trader.forecast.generate import Generator
from quant_trader.forecast.network import TAUS, Forecaster, Store
from quant_trader.forecast.panel import OUT, TARGETS

REPORTS = resolve_path("reports/forecast")
LIVE = "live"  # 預測指令使用的期間；它的檢查期很短，不畫損失曲線
WARMUP = 0.05
ROOT = np.sqrt([d for d, _ in TARGETS])
CHECKED = 50_000  # 每輪記錄損失時，訓練與檢查期各抽幾筆樣本
PER_SAMPLE = ["pos", "code", "core", "fund", "vol", "price", "y", "x", "day", "end", "trend"]  # 樣本檔裡每筆樣本一列的陣列


def load_store(device, pool="main"):
    """main 只載入主要股票與 ETF 的樣本，記憶體約為 wide 的三分之一。"""
    panels = []
    for m in CFG["markets"]:
        saved = np.load(OUT / f"{m}.npz")
        keep = saved["core"] | saved["fund"] if pool == "main" else slice(None)
        panels.append({name: saved[name][keep] if name in PER_SAMPLE else saved[name] for name in saved.files})
    return Store(panels, device)


def settings(run):
    return CFG["train"] | CFG["runs"][run]


def baseline(store, rows, opening=None):
    """各市場樣本的目標分位數與趨勢標籤比例；opening：先從目標扣掉的預期跳空由哪些特徵相加。"""
    y = store.y[rows]
    if opening is not None:
        y = y - (store.x[rows] @ opening)[:, None] / ROOT
    base, prior = [], []
    for m in range(len(CFG["markets"])):
        part = store.market[rows] == m
        base.append(np.quantile(y[part], TAUS, axis=0).T)
        prior.append(store.trend[rows][part].mean(axis=0))
    return np.stack(base), np.stack(prior)


def historical(store, rows):
    """只用歷史波動推估的對照模型。"""
    nothing = np.zeros(len(store.columns))
    return Forecaster("features", None, *baseline(store, rows), nothing, nothing + 1, nothing).to(store.device)


def recency(day, cut, half_life):
    """樣本抽中的機率：離 cut 每早 half_life 年減半。"""
    age = (np.datetime64(cut) - day) / np.timedelta64(365, "D")
    weight = 0.5 ** (age / half_life)
    return weight / weight.sum()


def restore(run, period):
    """由存檔重建訓練好的模型，不需要訓練資料。"""
    s, state = settings(run), torch.load(REPORTS / run / period / "model.pt", map_location="cpu", weights_only=True)

    def stats(prefix=""):
        return [state[prefix + name] for name in ("base", "prior", "center", "scale", "opening")]

    if s["arm"] == "generative":
        model = Generator(s["model"])
    else:
        start = Forecaster("features", None, *stats("start.")) if "start.base" in state else None
        model = Forecaster(s["arm"], s["model"], *stats(), start)
    if model.state_dict().keys() != state.keys():
        raise ValueError(f"{run} {period} 的權重是用舊的網路結構訓練的；請先重跑 panel 與 train")
    model.load_state_dict(state)
    return model


def create(run, period, store):
    """尚未訓練的模型。"""
    s = settings(run)
    if s["arm"] == "generative":
        return Generator(s["model"]).to(store.device)
    rows = store.before(CFG["periods"][period]["train"], s["pool"])
    x, dropped = store.x[rows], np.isin(store.columns, [*s["drop"], *EARLIER, *([*QUOTES, LEFT] if s["opened"] else OPENED)])
    scale = x.std(axis=0) + 1e-6
    scale[store.columns == LEFT] = scale[store.columns == f"{LEFT}_before_closes"]  # 樣本裡都是 0，尺度取自前一晚的情況
    scale[dropped] = np.inf  # 拿掉的輸入標準化後固定是 0
    opening = np.isin(store.columns, OPENING) & ~dropped
    stats = (*baseline(store, rows, opening), x.mean(axis=0), scale, opening)
    start = None if s["arm"] == "features" else restore("features", period)
    model = Forecaster(s["arm"], s["model"], *stats, start, s["dropout"], s["noise"])
    if s["init"]:
        model.backbone.load_state_dict(restore(s["init"], period).backbone.state_dict())
    return model.to(store.device)


def fit(run, period, store):
    s, dates, folder = settings(run), CFG["periods"][period], REPORTS / run / period
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(s["seed"])
    model = create(run, period, store)
    rows = store.before(dates["train"], s["pool"])
    anchors, allowed = store.anchors(rows, s["span"]), store.allow(rows)
    chance = recency(store.day[anchors], dates["train"], s["half_life"])
    watched = {
        name: np.random.default_rng(0).choice(part, min(CHECKED, len(part)), replace=False)
        for name, part in dict(train=store.before(dates["train"]), check=store.between(*dates["check"])).items()
    }

    def losses(net):
        return {name: net.validate(store, part, s) for name, part in watched.items()}

    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(s["ema"]))
    optimizer = torch.optim.AdamW(model.groups(s), weight_decay=s["weight_decay"], fused=store.device == "cuda")
    total = s["epochs"] * s["steps"]

    def rate(step):
        return min((step + 1) / (WARMUP * total), 0.5 * (1 + math.cos(math.pi * min(step / total, 1))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    parts = dict(model=model, average=average, optimizer=optimizer, scheduler=scheduler)
    resume = folder / "last.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)  # 留在主記憶體，不佔顯示卡
        if state["settings"] != s | dates:
            raise ValueError(f"{run} {period} 的設定已變更，請換版本名稱，或先移走 {folder}")
        for name, part in parts.items():
            part.load_state_dict(state[name])
        history = state["history"]
    else:
        own = s["arm"] == "generative" or s["opened"]  # 逐根生成的損失是另一把尺
        start = model if own else historical(store, store.before(dates["train"]))
        history = [dict(epoch=0) | losses(start)]
    print(run, period, "訓練樣本", len(rows), "起點損失", history[0], flush=True)
    for epoch in range(len(history), s["epochs"] + 1):
        began = time.time()
        order = np.random.default_rng(s["seed"] + epoch).choice(anchors, (s["steps"], s["batch"]), p=chance)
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
        history.append(dict(epoch=epoch) | losses(average.module))
        change = {name: f"{history[-1][name] / history[0][name] - 1:+.2%}" for name in watched}
        print(f"  第 {epoch} 輪　訓練 {change['train']}　檢查 {change['check']}　{time.time() - began:.0f} 秒", flush=True)
        state = {name: part.state_dict() for name, part in parts.items()}
        torch.save(state | dict(history=history, settings=s | dates), resume)
    torch.save(average.module.state_dict(), folder / "model.pt")
    (folder / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", choices=list(CFG["runs"]))
    parser.add_argument("--periods", nargs="+", choices=list(CFG["periods"]), default=list(CFG["periods"]))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    pool = "wide" if any(settings(run)["pool"] == "wide" for run in args.runs) else "main"
    store = load_store("cuda" if torch.cuda.is_available() else "cpu", pool)
    for run in args.runs:
        for period in args.periods:
            fit(run, period, store)


if __name__ == "__main__":
    main()
