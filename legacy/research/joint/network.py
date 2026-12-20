"""一組跨市場的 Kronos 低秩參數與一個三期方向頭。"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.indexed.adapter import Direction
from research.indexed.encode import CFG, ROOT
from research.joint.inputs import H, SPEC

STAGES = ("base", "technical", "institution", "full")
TECH = ("ma", "kd", "bb", "volume", "rsi", "adx")
INSTITUTIONS = ("foreign", "trust", "dealer")
REMOVE = TECH + INSTITUTIONS + ("credit",)


def group(name):
    if name.startswith("tech_"):
        key = name.split("_")[2]
        if key.startswith(("bias", "slope")):
            return "ma"
        if key == "rsi":
            return "rsi"
        if key in ("di", "adx"):
            return "adx"
        if key in ("k", "d", "kd"):
            return "kd"
        if key in ("position", "width"):
            return "bb"
        return "volume"
    if name.startswith(("local_", "total_")):
        key = name.split("_")[1]
        return "credit" if key in ("margin", "short") else key
    return "base"


def masks(columns):
    active = ["base"]
    groups = [group(c) for c in columns]
    result = {}
    for name, added in zip(STAGES, [[], TECH, INSTITUTIONS, ["credit"]]):
        active.extend(added)
        result[name] = torch.tensor([g in active for g in groups])
    for key in REMOVE:
        result["no_"+key] = torch.tensor([g != key for g in groups])
    return result


def standardize(frame, params):
    raw = torch.tensor(frame.reindex(columns=params["columns"]).to_numpy(), dtype=torch.float32)
    z = (raw - params["center"]) / params["scale"]
    # 缺資料或該折尚無歷史的欄位一律中性化。遮罩也在標準化後套用。
    return torch.where(torch.isfinite(z) & params["seen"], z.clamp(-4, 4), 0.)


class Joint(nn.Module):
    def __init__(self, norm, width, fields):
        super().__init__()
        self.kronos = Direction(norm, width, outputs=len(H)+1)
        self.linear = nn.Linear(fields, len(H)+1, bias=False)
        nn.init.zeros_(self.linear.weight)

    def encode(self, own, index, is_index):
        # 本身是指數時只走一次。個股同時輸入本地指數，兩者用同一個方向頭。
        logits = self.kronos(own)
        market = self.kronos(index)
        return torch.where(is_index[:, None], logits, (logits + market) / 2)

    def forward(self, own, index, is_index, features):
        return self.encode(own, index, is_index) + self.linear(features)


def strata(frame):
    return (2 * frame.market.eq("US").astype(int) + frame.is_index.astype(int)).to_numpy()


def relative_rank(train):
    """當日同市場可評分股票的橫斷面百分位。指數不參與排名。"""
    valid = train.is_index.eq(0) & train.relative_target.notna()
    stocks = train[valid]
    g = stocks.groupby(["market", "date"]).relative_target
    n = g.transform("size")
    target = ((g.rank(method="average") - .5) / n).where(n > 1)
    return torch.tensor(target.reindex(train.index).to_numpy(), dtype=torch.float32)


def fit(data, rows):
    frame, stock, index = data
    train = frame.iloc[rows]
    src = train.filter(regex="^(is_|own_|idx_|tech_|total_|local_)")
    fields = list(src.columns)
    params = dict(columns=fields, center=torch.tensor(src.mean().fillna(0).values, dtype=torch.float32),
                  scale=torch.tensor(src.std(ddof=0).fillna(0).values, dtype=torch.float32).clamp_min(1e-5),
                  seen=torch.tensor(src.count().values >= 30))
    x = standardize(train, params)
    y = torch.tensor(train[[f"up{h}" for h in H]].values, dtype=torch.float32)
    if not torch.isfinite(y).all():
        raise ValueError("訓練標籤未到期")
    kind = torch.tensor(strata(train))
    counts = kind.bincount(minlength=4)
    if not counts.all():
        raise ValueError("市場或指數訓練樣本缺漏")
    params["prior"] = torch.stack([y[kind == i].mean(0) for i in range(4)])
    rank = relative_rank(train)
    weights = len(train) / (4 * counts[kind].float())
    pos = torch.tensor(train.pos.to_numpy())
    own, idx = torch.as_tensor(stock[rows]), torch.as_tensor(index)
    torch.manual_seed(SPEC["seed"])
    norm = torch.from_numpy(np.load(ROOT / "hidden/norm.npy"))
    net = Joint(norm, stock.shape[1], len(fields))
    options = masks(fields)
    stages = torch.stack([options[k] for k in STAGES])
    optimizer = torch.optim.AdamW(net.parameters(), lr=SPEC["lr"])
    for _ in range(SPEC["epochs"]):
        for b in torch.randperm(len(train)).split(SPEC["batch"]):
            enabled = stages[torch.randint(len(stages), (len(b),))]
            pred = net(own[b], idx[pos[b]], kind[b] % 2 == 1, x[b] * enabled)
            loss = F.binary_cross_entropy_with_logits(pred[:, :-1], y[b], reduction="none").mean(1)
            rank_loss = F.binary_cross_entropy_with_logits(pred[:, -1], rank[b].nan_to_num(), reduction="none")
            loss = loss + torch.where(rank[b].isfinite(), rank_loss, 0.)
            optimizer.zero_grad()
            (loss * weights[b]).mean().backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
    return net.eval(), params


@torch.inference_mode()
def predict(net, params, frame, stock, index):
    x = standardize(frame, params)
    base = params["prior"][strata(frame)]
    flags = torch.tensor(frame.is_index.to_numpy(), dtype=torch.bool)
    pos = torch.tensor(frame.pos.to_numpy())
    logits = []
    for i in range(0, len(frame), 1024):
        block = slice(i, i+1024)
        logits.append(net.encode(torch.as_tensor(stock[block]), torch.as_tensor(index[pos[block].numpy()]), flags[block]))
    common = torch.cat(logits)
    out = {"prior": base.numpy()}
    for k, mask in masks(params["columns"]).items():
        raw = torch.sigmoid(common + net.linear(x * mask))
        out[k] = (base + params.get("shrink", 1.) * (raw[:, :-1] - base)).numpy()
        out["rank_"+k] = raw[:, -1].numpy()
    return out
