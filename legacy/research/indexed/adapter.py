"""最後一層 FFN 的低秩更新，以及使用本地市場狀態的收盤方向模型。"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.indexed.encode import CFG


class Direction(nn.Module):
    def __init__(self, norm, width, adapt=True, outputs=None):
        super().__init__()
        self.register_buffer("norm", norm)
        self.down = nn.Linear(width - len(norm), CFG["rank"], bias=False)
        self.up = nn.Linear(CFG["rank"], len(norm), bias=False)
        nn.init.zeros_(self.up.weight)
        self.head = nn.Linear(len(norm), outputs or len(CFG["horizons"]))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.adapt = adapt

    def forward(self, inputs):
        y, g = inputs.float().split([len(self.norm), self.down.in_features], dim=1)
        if self.adapt:
            y = y + self.up(self.down(g))
        z = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + 1e-5) * self.norm
        return self.head(F.dropout(z, .2, self.training))


def learn(norm, state, target, adapt=True):
    torch.manual_seed(CFG["seed"])
    net = Direction(norm, state.shape[1], adapt)
    optimizer = torch.optim.AdamW(net.parameters(), lr=CFG["lr"])
    inputs = torch.as_tensor(state)
    truth = torch.as_tensor(target, dtype=torch.float32)
    for _ in range(CFG["epochs"]):
        for batch in torch.randperm(len(truth)).split(CFG["train_batch"]):
            optimizer.zero_grad()
            logits = net(inputs[batch])
            loss = F.binary_cross_entropy_with_logits(logits, truth[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
    net.eval()
    return net


@torch.inference_mode()
def scores(net, state):
    return torch.cat([net(x) for x in torch.as_tensor(state).split(1024)]).numpy()


def design(x, z, stock, market):
    """以相同方向頭壓縮個股與指數隱狀態，避免為每天重複的指數訓練高維分類器。"""
    return {
        "price": x,
        "stock": np.column_stack([x, stock]),
        "indexed": np.column_stack([x, stock, z, market]),
    }


def ridge(data, target, penalty):
    # 以訓練段估計中心與尺度。懲罰係數乘樣本數，避免擴展視窗時正則化失效。
    x = torch.as_tensor(data, dtype=torch.float64)
    y = torch.as_tensor(target, dtype=torch.float64)
    center = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-6)
    z = ((x - center) / scale).clamp(-4, 4)
    mean = z.mean(0)
    z = z - mean
    prior = y.mean(0)
    a = z.T @ z + (penalty * len(z)) * torch.eye(z.shape[1], dtype=z.dtype)
    coef = torch.linalg.solve(a, z.T @ (y - prior))
    return dict(center=center, scale=scale, mean=mean, prior=prior, coef=coef)


def apply(params, data, vol=False):
    x = torch.as_tensor(data, dtype=torch.float64)
    z = ((x - params["center"]) / params["scale"]).clamp(-4, 4) - params["mean"]
    pred = params["prior"] + z @ params["coef"]
    if vol:
        return pred.clamp(-12, 0).exp().numpy()
    return pred.clamp(.01, .99).numpy()


def vol_design(frame, direction):
    def logvol(prefix):
        cols = [f"{prefix}{n}" for n in CFG["vol_windows"]]
        return np.log(frame[cols].clip(lower=1e-5).to_numpy())

    own = logvol("own")
    return {"v_stock": np.column_stack([direction["stock"], own]),
            "v_indexed": np.column_stack([direction["indexed"], own, logvol("bench")])}


def qlike(real, predicted):
    ratio = (np.maximum(real, 1e-5) / predicted)**2
    return ratio - np.log(ratio) - 1
