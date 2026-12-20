"""因果編碼。只儲存預訓練層的輸出，不在行情快取存模型標籤。"""
import hashlib
import time
from datetime import date

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from quant_trader.config import CONFIG_DIR, load_yaml, resolve_path
from quant_trader.data.market import COLUMNS, PRICE_COLUMNS, fetch_ohlcv
from research.broad.snapshot import ROOT as BROAD, america, download, SOURCES
from research.kronos.forecast import load_predictor

CFG = load_yaml(CONFIG_DIR / "indexed.yaml")
ROOT = resolve_path("data/indexed")
OUT = resolve_path("reports/indexed")


def acquire():
    ROOT.mkdir(parents=True, exist_ok=True)
    missing = [s for s in CFG["markets"]["US"]["symbols"] if not (ROOT / f"{s}.parquet").exists()]
    if missing:
        download(SOURCES, BROAD)
        us = america(missing, BROAD, CFG["history"]).sort_values(["symbol", "date"])
        us[PRICE_COLUMNS] = us[PRICE_COLUMNS].mul(us.groupby("symbol").multiplier.cumprod(), axis=0)
        us["date"] = pd.to_datetime(us.date)
        for symbol, group in us.groupby("symbol"):
            group.set_index("date")[COLUMNS].to_parquet(ROOT / f"{symbol}.parquet")
    for s in [CFG["markets"]["US"]["secondary"], *(x["index"] for x in CFG["markets"].values()), *CFG["markets"]["TW"]["symbols"]]:
        path = ROOT / f"{s}.parquet"
        if not path.exists():
            bars = fetch_ohlcv(s, date.fromisoformat(CFG["history"]), date.fromisoformat(CFG["end"]))
            bars.to_parquet(path)
            time.sleep(1)


def clean(bars, market, index=False):
    """不回溯更改早期價格。指數歷史無量時以零值保留價格。"""
    if not bars.index.is_monotonic_increasing or bars.index.has_duplicates:
        raise ValueError("行情重複或未排序")
    good = bars[PRICE_COLUMNS].gt(0).all(axis=1) & np.isfinite(bars[COLUMNS]).all(axis=1)
    good &= (bars.high >= bars[["open", "close"]].max(axis=1)) & (bars.low <= bars[["open", "close"]].min(axis=1))
    good &= bars.volume.ge(0) if index else bars.volume.gt(0)
    frame = bars.loc[good, COLUMNS].astype(float).copy()
    ratio = frame.open / frame.close.shift()
    lo, hi = (.7, 1.4) if market == "TW" else (.35, 3.)
    gap = frame.index.to_series().diff().dt.days > 30
    frame["segment"] = ((ratio < lo) | (ratio > hi) | gap).cumsum()
    return frame


def series(symbol, market):
    f = pd.read_parquet(ROOT / f"{symbol}.parquet").loc[CFG["history"]:CFG["end"]]
    return clean(f, market, symbol == CFG["markets"][market]["index"])


def windows(frame, n=CFG["normalize"], warm=CFG["warmup"]):
    """每根 K 以自身為右端標準化，季度開頭加上前段暖身，僅保留本季的輸出。"""
    for _, part in frame.groupby("segment"):
        raw = part[COLUMNS].assign(amount=part.volume * part[PRICE_COLUMNS].mean(axis=1))
        if len(raw) < n + warm:
            continue
        # 舊資料偶有極大成交量，遞推方差會把數值誤差留到幾十年後。
        # 每列獨立重算，確保批次回放和截短歷史做即時預測使用相同的視窗。
        view = np.lib.stride_tricks.sliding_window_view(raw.to_numpy(), n, axis=0)
        scaled = (view[:, :, -1] - view.mean(-1)) / (view.std(-1) + 1e-5)
        values = np.clip(scaled, -5, 5).astype(np.float32)
        idx = raw.index[n-1:]
        times = np.stack([idx.minute, idx.hour, idx.dayofweek, idx.day, idx.month], axis=1)
        for loc in idx.to_series().groupby(idx.to_period("Q")).indices.values():
            begin, stop = max(warm, loc[0]), loc[-1]+1
            if begin < stop:
                yield values[begin-warm:stop], times[begin-warm:stop], idx[begin:stop]


@torch.inference_mode()
def hidden(predictor, x, t, check=False):
    model = predictor.model
    tokens = predictor.tokenizer.encode(x, half=True)
    z = model.embedding(tokens) + model.time_emb(t)
    for block in model.transformer[:-1]:
        z = block(z)
    layer = model.transformer[-1]
    z = z + layer.self_attn(layer.norm1(z))
    n = layer.norm2(z)
    g = F.silu(layer.ffn.w1(n)) * layer.ffn.w3(n)
    y = z + layer.ffn.w2(g)
    if check:
        _, ref = model.decode_s1(*tokens, t)
        torch.testing.assert_close(model.norm(y), ref, rtol=1e-4, atol=1e-5)
        # 同一批次截去後段，逐時輸出應不變。
        cutoff = x.size(1) // 2
        shorter, _ = hidden(predictor, x[:1, :cutoff], t[:1, :cutoff])
        torch.testing.assert_close(shorter, y[:1, :cutoff], rtol=2e-4, atol=2e-4)
    return y, g


def encode(frame, predictor, device, check=False):
    blocks = list(windows(frame))
    output, dates = [], []
    for start in range(0, len(blocks), CFG["batch"]):
        batch = blocks[start:start+CFG["batch"]]
        pad = torch.nn.utils.rnn.pad_sequence
        x, t = [pad([torch.as_tensor(item[i]) for item in batch], batch_first=True).to(device)
                for i in (0, 1)]
        y, g = hidden(predictor, x, t, check and start == 0)
        for i, (_, _, index) in enumerate(batch):
            begin = CFG["warmup"]
            block = torch.cat((y[i], g[i]), dim=-1)[begin:begin+len(index)]
            output.append(block.half().cpu().numpy())
            dates.extend(index)
    values = np.concatenate(output)
    if not np.isfinite(values).all():
        raise ValueError("編碼非有限值")
    return pd.DatetimeIndex(dates), values


def key(frame):
    digest = hashlib.sha256(pd.util.hash_pandas_object(frame).values.tobytes())
    digest.update(str((CFG["normalize"], CFG["warmup"], "Kronos-base-q2")).encode())
    return digest.hexdigest()


def cache_path(symbol, frame):
    return ROOT / "hidden" / f"{symbol}_{key(frame)[:20]}.npz"


def main():
    acquire()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = load_predictor("Kronos-base")
    predictor.model.to(device).eval()
    predictor.tokenizer.to(device).eval()
    folder = ROOT / "hidden"
    folder.mkdir(exist_ok=True)
    np.save(folder / "norm.npy", predictor.model.norm.weight.detach().cpu().numpy())
    start = time.monotonic()
    checked = False
    markets = CFG["markets"]
    for i in range(max(len(x["symbols"]) for x in markets.values()) + 1):
        for m, config in markets.items():
            if i > len(config["symbols"]):
                continue
            symbol = config["index"] if i == 0 else config["symbols"][i-1]
            bars = series(symbol, m)
            path = cache_path(symbol, bars)
            if path.exists():
                continue
            dates, values = encode(bars, predictor, device, check=not checked)
            checked = True
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, dates=dates.to_numpy(), values=values)
            tmp.replace(path)
            print(i, symbol, len(dates), dates[0].date(), dates[-1].date(), round(time.monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    main()
