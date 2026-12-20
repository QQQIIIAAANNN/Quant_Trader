"""凍結 tokenizer，以低秩更新和額外特徵聯合估計扣費方向、未來日波動。"""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from quant_trader.backtest.flows import flow_features
from quant_trader.data.chips import FLOW_COLUMNS
from research.trend.evaluate import OUT
from research.trend.panel import END, PARAMS, SETTINGS, Market, observations, prices, resolve_path
from research.trend.tune import CFG, TrendHead, features, fit, inputs, load_predictor

SPEC = PARAMS["multitask"]
CHIPS = [*FLOW_COLUMNS, "streak", "has_flows"]
PATTERNS = ["body", "upper", "lower", "gap", "momentum", "breakout", "volume_ratio", "hv"]


def factors(bars, flows=None, spec=SPEC):
    """bars 先對齊交易日曆。缺日不能被滾動視窗跨過。"""
    b = bars.where(bars.volume > 0)
    n = spec["window"]
    top = b[["open", "close"]].max(axis=1)
    bottom = b[["open", "close"]].min(axis=1)
    width = (b.high - b.low).where(b.high > b.low)
    result = pd.DataFrame(dict(
        body=(b.close - b.open) / width, upper=(b.high - top) / width, lower=(bottom - b.low) / width,
        gap=b.open / b.close.shift() - 1, momentum=b.close.pct_change(n, fill_method=None),
        breakout=b.close / b.high.shift().rolling(n).max() - 1,
        volume_ratio=np.log(b.volume / b.volume.shift().rolling(n).median()),
        hv=np.log(b.close).diff().rolling(n).std(),
    ))
    result[CHIPS] = np.nan
    if flows is not None:
        ratio = flow_features(flows, b.volume, [spec["flow_window"]])
        result[FLOW_COLUMNS] = ratio.to_numpy()
        net = flows.reindex(b.index)[FLOW_COLUMNS].sum(axis=1, min_count=len(FLOW_COLUMNS))
        streak = net.where(b.volume > 0).rolling(spec["streak"]).min().shift()
        result["streak"] = (streak > 0).where(streak.notna()).astype(float)
    result["has_flows"] = result[CHIPS[:-1]].notna().all(axis=1).astype(float)
    return result.replace([np.inf, -np.inf], np.nan)


def extras(symbol, bars, spec=SPEC):
    cfg = SETTINGS["data"]
    path = resolve_path(cfg["cache_dir"]) / f"flows_{symbol}_{cfg['history_start']}_{END}.parquet"
    flows = pd.read_parquet(path) if symbol.endswith((".TW", ".TWO")) and path.exists() else None
    return factors(bars, flows, spec)


def samples(market, start, end):
    frame, _ = observations(market, start, end)
    calendar = prices("SPY" if market == Market.US else "_TWII").index
    rows = []
    for symbol, part in frame.groupby("symbol", sort=False):
        bars = prices(symbol).reindex(calendar)
        x = extras(symbol, bars)
        for row in part.itertuples(index=False):
            past = bars.loc[:row.date].tail(PARAMS["lookback"])
            future = bars.loc[row.entry:row.end]
            if (len(past) != PARAMS["lookback"] or len(future) != PARAMS["horizon"]
                    or not past.volume.gt(0).all() or past.isna().any().any()
                    or not future.volume.gt(0).all() or not x.at[row.date, "hv"] > 0):
                continue
            returns = np.diff(np.log(np.r_[future.open.iloc[0], future.close.to_numpy()]))
            if np.isfinite(returns).all() and returns.std(ddof=1) > 0:
                rows.append(dict(**row._asdict(), **x.loc[row.date].to_dict(), realized=returns.std(ddof=1)))
    return pd.DataFrame(rows)


def normalize(frame, training, columns):
    train = frame.loc[training, columns]
    center = train.mean().fillna(0)
    scale = train.std().replace(0, 1).fillna(1)
    # 缺籌碼用訓練均值補，另有可用旗標。測試集不參與尺度估計。
    inputs = ((frame[columns] - center) / scale).fillna(0.).clip(-5, 5)
    return inputs.to_numpy(dtype="float32"), dict(center=center.to_dict(), scale=scale.to_dict())


class JointHead(TrendHead):
    def __init__(self, norm, y, g, extra, rank=CFG["rank"]):
        super().__init__(norm, y.size(1), g.size(1), rank)
        self.volatility = nn.Linear(y.size(1), 1)
        self.side = nn.Linear(extra, 2, bias=False) if extra else None
        if self.side is not None:
            nn.init.zeros_(self.side.weight)

    def forward(self, y, g, x):
        hidden = self.encode(y, g)
        predictions = torch.cat([self.classifier(hidden), self.volatility(hidden)], dim=1)
        return predictions if self.side is None else predictions + self.side(x)


def train_joint(norm, y, g, x, target):
    torch.manual_seed(CFG["seed"])
    head = JointHead(norm, y, g, x.size(1)).to(y.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=CFG["lr"])
    torch.manual_seed(CFG["seed"])
    for _ in range(CFG["epochs"]):
        for i in torch.randperm(len(target)).split(CFG["batch"]):
            pred = head(y[i], g[i], x[i])
            direction = F.binary_cross_entropy_with_logits(pred[:, 0], target[i, 0])
            risk = F.smooth_l1_loss(pred[:, 1], target[i, 1])
            optimizer.zero_grad()
            (direction + SPEC["vol_weight"] * risk).backward()
            optimizer.step()
    return head.eval()


def calibrate(valid):
    """固定市場用校準期方向基準率縮減過度自信，並校正波動的均方尺度。"""
    if valid.empty or not valid[["raw_vol", "realized"]].gt(0).all().all():
        raise ValueError("無法估計市場校準值")
    prior = valid.net.gt(0).mean()

    def loss(w):
        return ((w * valid.raw_p + (1-w) * prior - valid.net.gt(0).astype(float)) ** 2).mean()

    weight = min(SPEC["blend"], key=loss)
    vol_scale = np.sqrt((valid.realized ** 2).mean() / (valid.raw_vol ** 2).mean())
    return dict(weight=weight, prior=float(prior), vol_scale=float(vol_scale))


def metrics(df):
    actual = df.net.gt(0)
    ratio = (df.realized / df.vol) ** 2
    return dict(n=len(df), dates=df.date.nunique(), base=actual.mean(), hit=((df.p >= .5) == actual).mean(),
                brier=((df.p - actual.astype(float)) ** 2).mean(),
                vol_mae=(df.vol - df.realized).abs().mean(), vol_bias=(df.vol - df.realized).mean(),
                qlike=(ratio - np.log(ratio) - 1).mean())


def main():
    out = OUT / "multitask"
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_start, is_end = SETTINGS["backtest"]["in_sample"]
    data = pd.concat([samples(m, a, b) for a, b in [(is_start, is_end), (PARAMS["validation_start"], END)]
                      for m in Market], ignore_index=True)
    train = data.end < SPEC["calibration_start"]
    valid = (data.date >= SPEC["calibration_start"]) & (data.end <= is_end)
    test = data.date >= PARAMS["validation_start"]
    if not data[train].end.max() < data[valid].date.min() <= data[valid].end.max() < data[test].date.min():
        raise ValueError("訓練、校準、保留期缺資料或重疊")
    if not data.loc[train & data.market.eq("TW"), "has_flows"].any():
        raise ValueError("缺台股訓練籌碼，請先建立 stocks 快照")
    print("fit, calibration, holdout:", train.sum(), valid.sum(), test.sum(), flush=True)
    predictor = load_predictor("Kronos-base")
    y, g = features(predictor, *inputs(data), device)
    norm = predictor.model.norm
    target = torch.tensor(np.column_stack([data.net.gt(0), np.log(data.realized / data.hv)]),
                          device=device, dtype=torch.float32)
    indices = torch.tensor(np.flatnonzero(train), device=device)
    summary, results = [], []
    for name, columns in [("direction_hv", None), ("joint", []), ("patterns", PATTERNS),
                          ("patterns_chips", PATTERNS + CHIPS)]:
        frame = data.copy()
        x, stats = normalize(frame, train, columns or [])
        x = torch.tensor(x, device=device)
        if columns is None:
            head = fit(norm, y[indices], g[indices], target[indices, 0], CFG["rank"])
            with torch.no_grad():
                frame["raw_p"] = head(y, g).sigmoid().cpu().numpy()
                frame["raw_vol"] = frame.hv
        else:
            head = train_joint(norm, y[indices], g[indices], x[indices], target[indices])
            with torch.no_grad():
                output = head(y, g, x).cpu()
                frame["raw_p"] = output[:, 0].sigmoid().numpy()
                bound = SPEC["max_log_adjustment"]
                frame["raw_vol"] = frame.hv * output[:, 1].clamp(-bound, bound).exp().numpy()
        params = {}
        for market, holdout in frame[test].groupby("market"):
            params[market] = c = calibrate(frame[valid & frame.market.eq(market)])
            raw = holdout.assign(model=name, p=holdout.raw_p, vol=holdout.raw_vol)
            final = raw.assign(p=c["weight"] * raw.p + (1-c["weight"]) * c["prior"],
                               vol=c["vol_scale"] * raw.vol)
            for stage, table in (("raw", raw), ("calibrated", final)):
                summary.append(dict(market=market, model=name, stage=stage, **metrics(table), **c))
            results.append(final)
        torch.save(dict(state=head.state_dict(), columns=columns, rank=CFG["rank"], spec=SPEC,
                        horizon=PARAMS["horizon"], lookback=PARAMS["lookback"],
                        calibration=params, **stats), out / f"{name}.pt")
    pd.concat(results).to_csv(out / "predictions.csv", index=False)
    report = pd.DataFrame(summary)
    report.to_csv(out / "metrics.csv", index=False)
    print(report.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
