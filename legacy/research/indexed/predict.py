"""以預測時可得的個股和本地大盤日 K 重建最後一根的條件機率。"""
import json
from datetime import timedelta
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from quant_trader.data.market import fetch_ohlcv
from quant_trader.data.store import cached
from research.indexed.encode import CFG, OUT, ROOT, clean, hidden, windows
from research.indexed.adapter import apply, design, scores, vol_design
from research.indexed.panel import features, volatility
from research.indexed.train import digest, restore
from research.kronos.forecast import load_predictor


def latest_state(frame):
    blocks = list(windows(frame.tail(260)))
    if not blocks or blocks[-1][-1][-1] != frame.index[-1]:
        raise ValueError("連續日 K 不足")
    x, t, _ = blocks[-1]
    predictor = load_predictor("Kronos-base")
    device = next(predictor.model.parameters()).device
    y, g = hidden(predictor, torch.tensor(x[None], device=device), torch.tensor(t[None], device=device))
    return torch.cat([y[:, -1], g[:, -1]], 1).half().cpu().numpy()


def benchmark(symbol, market, day):
    path = ROOT / f"{symbol}.parquet"
    if path.exists() and day <= pd.Timestamp(CFG["end"]):
        raw = pd.read_parquet(path).loc[:day]
    else:
        def fetch():
            raw = fetch_ohlcv(symbol, day.date() - timedelta(days=500), day.date())
            if raw.empty or raw.index[-1] != day:
                raise ValueError("大盤尚未收盤或缺值")
            return raw

        raw = cached(symbol, fetch, ROOT / "live" / str(day.date()))
    index = clean(raw.loc[:day], market, index=True)
    if index.empty or index.index[-1] != day:
        raise ValueError("指數日期不同步")
    return index.tail(260)


@lru_cache(maxsize=8)
def context(market, day, sha):
    if digest(OUT / f"{market}.pt") != sha:
        raise ValueError("權重版本不符")
    models, fits, choice = restore(market)
    net = models["adapted"]
    cfg = CFG["markets"][market]
    index = benchmark(cfg["index"], market, day)
    secondary = benchmark(cfg["secondary"], market, day) if "secondary" in cfg else None
    return net, fits, choice, index, secondary, scores(net, latest_state(index))


def predict(market, history, day):
    if day < pd.Timestamp(CFG["holdout"]):
        raise ValueError("預測日早於權重鎖定日")
    lock = json.loads((OUT / "lock.json").read_text(encoding="utf-8"))
    sha = lock[market]["sha256"]
    net, fits, choice, index, secondary, embedding = context(market, day, sha)
    bars = clean(history.loc[:day], market).tail(260)
    if bars.empty or bars.index[-1] != day:
        raise ValueError("缺少預測日個股收盤")
    x, z = features(bars, index, secondary)
    inputs = design(x.tail(1).to_numpy(), z.tail(1).to_numpy(), scores(net, latest_state(bars)), embedding)
    inputs.update(vol_design(volatility(bars, index).tail(1), inputs))
    if not np.isfinite(inputs["v_indexed"]).all():
        raise ValueError("指數或個股特徵不完整")
    result = dict(name=CFG["markets"][market]["name"], day=str(day.date()), model=sha,
                  stress=bool(z.stress.iloc[-1]), beta=float(z.down_beta.iloc[-1]))
    for method in ("stock", "indexed", "v_stock", "v_indexed"):
        result[method] = {}
        for j, h in enumerate(CFG["horizons"]):
            params = fits[method][choice[method][str(h)]]
            result[method][str(h)] = float(apply(params, inputs[method], method.startswith("v_"))[0, j])
    return result
