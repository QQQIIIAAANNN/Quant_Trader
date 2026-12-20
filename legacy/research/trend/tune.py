"""以 Kronos 最後一層 FFN 的低秩更新與二元分類頭預測扣成本方向。"""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from research.kronos.forecast import COLUMNS, load_predictor
from research.trend.panel import END, Market, PARAMS, SETTINGS, observations, prices, resolve_path

CFG = PARAMS["training"]


def inputs(frame):
    """每個視窗獨立標準化，保留漲跌幅、影線、相對成交量與日曆。"""
    bars = {s: prices(s) for s in frame.symbol.unique()}
    values, stamps = [], []
    for row in frame.itertuples():
        w = bars[row.symbol].loc[:row.date, COLUMNS].tail(PARAMS["lookback"])
        if len(w) != PARAMS["lookback"] or w.index[-1] != row.date:
            raise ValueError(f"{row.symbol} {row.date} 視窗不完整")
        amount = w.volume * w[["open", "high", "low", "close"]].mean(axis=1)
        x = w.assign(amount=amount).to_numpy(dtype=np.float32)
        values.append((x - x.mean(0)) / (x.std(0) + 1e-5))
        idx = w.index
        stamps.append(np.stack([idx.minute, idx.hour, idx.day_of_week, idx.day, idx.month], axis=1))
    values = torch.tensor(np.stack(values)).clamp(-5, 5)
    if not values.isfinite().all():
        raise ValueError("視窗含缺值")
    return values, torch.tensor(np.stack(stamps))


@torch.no_grad()
def features(predictor, values, stamps, device):
    """僅微調最後的 w2，所以可預先算出 w2 輸入與未更新時的殘差和。"""
    model = predictor.model.to(device).requires_grad_(False)
    tokenizer = predictor.tokenizer.to(device)
    outputs, gated = [], []
    for x, t in zip(values.split(CFG["batch"]), stamps.split(CFG["batch"])):
        tokens = tokenizer.encode(x.to(device), half=True)
        z = model.embedding(tokens) + model.time_emb(t.to(device))
        for block in model.transformer[:-1]:
            z = block(z)
        layer = model.transformer[-1]
        z = (z + layer.self_attn(layer.norm1(z)))[:, -1]
        n = layer.norm2(z)
        g = F.silu(layer.ffn.w1(n)) * layer.ffn.w3(n)
        y = z + layer.ffn.w2(g)
        if not outputs:
            _, ref = model.decode_s1(*tokens, t.to(device))
            torch.testing.assert_close(model.norm(y), ref[:, -1], rtol=1e-4, atol=1e-5)
        outputs.append(y)
        gated.append(g)
    return torch.cat(outputs), torch.cat(gated)


class TrendHead(nn.Module):
    def __init__(self, norm, hidden, width, rank):
        super().__init__()
        self.norm = norm.requires_grad_(False)
        self.classifier = nn.Linear(hidden, 1)
        self.adapter = None
        if rank:
            self.adapter = nn.Sequential(nn.Linear(width, rank, bias=False), nn.Linear(rank, hidden, bias=False))
            nn.init.zeros_(self.adapter[-1].weight)

    def encode(self, y, g):
        if self.adapter is not None:
            y = y + self.adapter(g)
        return self.norm(y)

    def forward(self, y, g):
        return self.classifier(self.encode(y, g)).squeeze(-1)


def fit(norm, y, g, labels, rank):
    torch.manual_seed(CFG["seed"])
    head = TrendHead(norm, y.size(1), g.size(1), rank).to(y.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=CFG["lr"])
    torch.manual_seed(CFG["seed"])
    for _ in range(CFG["epochs"]):
        for idx in torch.randperm(len(labels)).split(CFG["batch"]):
            loss = F.binary_cross_entropy_with_logits(head(y[idx], g[idx]), labels[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return head.eval()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = resolve_path("reports/trend")
    out.mkdir(parents=True, exist_ok=True)
    train = pd.concat([observations(m, *SETTINGS["backtest"]["in_sample"])[0] for m in Market])
    test = pd.concat([observations(m, PARAMS["validation_start"], END)[0] for m in Market]).copy()
    if train.end.max() >= test.date.min():
        raise ValueError("訓練與測試重疊")
    values, stamps = inputs(pd.concat([train, test]))
    labels = torch.tensor((train.net > 0).to_numpy(), device=device, dtype=torch.float32)
    print(device, len(train), len(test), flush=True)
    for name in PARAMS["models"]:
        predictor = load_predictor(name)
        y, g = features(predictor, values, stamps, device)
        for rank in [0, CFG["rank"]]:
            key = f"{name}_r{rank}"
            head = fit(predictor.model.norm, y[:len(train)], g[:len(train)], labels, rank)
            torch.save(head.state_dict(), out / f"{key}.pt")
            with torch.no_grad():
                test[key] = head(y[len(train):], g[len(train):]).sigmoid().cpu().numpy()
            print(key, flush=True)
    test.to_csv(out / "predictions.csv", index=False)


if __name__ == "__main__":
    main()
