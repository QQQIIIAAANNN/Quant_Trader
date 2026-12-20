"""用已微調的權重重播固定快照單日。只需當日以前的資料。"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from quant_trader.config import market_of, tradable_tickers
from research.trend.multitask import END, OUT, PARAMS, JointHead, extras, features, inputs, load_predictor
from research.trend.panel import Market, UNIVERSE, prices, technical


def signal_day(day, spec):
    rows = []
    for m in Market:
        calendar = prices("SPY" if m == Market.US else "_TWII").loc[:day].index
        if not len(calendar) or calendar[-1] != day:
            continue
        for symbol in tradable_tickers(UNIVERSE):
            if market_of(symbol) != m:
                continue
            raw = prices(symbol).loc[:day]
            bars = raw.reindex(calendar)
            past = bars.tail(PARAMS["lookback"])
            if (len(past) < PARAMS["lookback"] or past.isna().any().any() or not past.volume.gt(0).all()
                    or not technical(raw, m).iloc[-1].liquid):
                continue
            info = extras(symbol, bars, spec).iloc[-1]
            if info.hv > 0:
                rows.append(dict(market=m.value, symbol=symbol, date=day, **info.to_dict()))
    if not rows:
        raise ValueError("訊號日無符合條件的資料，請確認為快照內交易日")
    return pd.DataFrame(rows)


@torch.no_grad()
def predict(data, saved):
    if saved["lookback"] != PARAMS["lookback"] or saved["horizon"] != PARAMS["horizon"]:
        raise ValueError("模型視窗與設定不同")
    predictor = load_predictor("Kronos-base")
    y, g = features(predictor, *inputs(data), "cpu")
    fields = saved["columns"]
    x = (data[fields] - pd.Series(saved["center"])) / pd.Series(saved["scale"])
    x = torch.tensor(x[fields].fillna(0).clip(-5, 5).to_numpy(dtype=np.float32))
    head = JointHead(predictor.model.norm, y, g, len(fields), saved["rank"])
    head.load_state_dict(saved["state"])
    result = head.eval()(y, g, x)
    params = pd.DataFrame([saved["calibration"][m] for m in data.market], index=data.index)
    scores = data[["date", "market", "symbol", "has_flows"]].copy()
    scores["raw_p"] = result[:, 0].sigmoid().numpy()
    scores["p"] = params.weight * scores.raw_p + (1 - params.weight) * params.prior
    limit = saved["spec"]["max_log_adjustment"]
    scores["vol"] = data.hv * result[:, 1].clamp(-limit, limit).exp().numpy() * params.vol_scale
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", type=pd.Timestamp, default=END)
    parser.add_argument("--checkpoint", type=Path, default=OUT / "multitask/patterns_chips.pt")
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not saved["columns"]:
        parser.error("請提供 patterns 或 patterns_chips 的聯合模型")
    scores = predict(signal_day(args.as_of, saved["spec"]), saved)
    folder = OUT / "multitask"
    folder.mkdir(parents=True, exist_ok=True)
    scores.to_csv(folder / f"{args.checkpoint.stem}_{args.as_of.date()}.csv", index=False)
    print(scores.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
