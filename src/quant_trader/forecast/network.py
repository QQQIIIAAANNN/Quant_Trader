"""預測模型：Kronos 編碼器，加上直接預測分位數與趨勢機率的輸出層。

直接輸出未來 K 線的分位數，不逐根抽樣：訓練目標就是評估指標，也不會累積自迴歸誤差。
features 版只用數值特徵，從「歷史波動 × 訓練期分位數」平移預期的開盤跳空後開始學修正；
Kronos 各版本再從訓練好的 features 版開始學修正，兩者的差距就是 Kronos 的貢獻。
隔日與之後的預測各用一個小網路：隔日看得到開盤前的報價，值得學得細；之後雜訊大，學太快會記住雜訊。
"""

import subprocess
import sys

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy, binary_cross_entropy_with_logits, one_hot

from quant_trader.config import FORECAST as CFG
from quant_trader.config import resolve_path
from quant_trader.forecast.features import OVERNIGHT, QUOTES
from quant_trader.forecast.panel import CONTEXT, HORIZONS, TARGETS

MODELS = resolve_path("data/models")
SOURCE = MODELS / "Kronos"
UPSTREAM = "https://github.com/shiyu-coder/Kronos.git"
TAUS = CFG["quantiles"]
HIDDEN = 256
CLIP = 5.0
OUTLIER = 15.0  # 標準化目標超過此值時截斷，避免單筆異常主導損失
NEXT = np.array([d == 1 for d, _ in TARGETS])  # 屬於隔日的價格目標


def upstream():
    """下載固定版本的 Kronos 原始碼，回傳其 model 模組。"""
    if not SOURCE.exists():
        subprocess.run(["git", "clone", "-q", UPSTREAM, str(SOURCE)], check=True)
        subprocess.run(["git", "-C", str(SOURCE), "checkout", "-q", CFG["model"]["repo"]], check=True)
    if str(SOURCE) not in sys.path:
        sys.path.append(str(SOURCE))
    import model

    return model


def weights(name):
    folder = MODELS / name
    if not (folder / "model.safetensors").exists():
        from huggingface_hub import snapshot_download

        snapshot_download(f"NeoQuasar/{name}", local_dir=folder)
    return folder


def pretrained(name):
    kronos = upstream()
    tokenizer = kronos.KronosTokenizer.from_pretrained(weights(CFG["model"]["tokenizer"]))
    backbone = kronos.Kronos.from_pretrained(weights(name))
    return tokenizer.eval().requires_grad_(False), backbone


def mixed(device):
    return torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda")


def scale_of(window):
    """每個視窗前 CONTEXT 根的平均與標準差；之後的 K 線不參與，避免洩漏未來。"""
    known = window[:, :CONTEXT]
    return known.mean(1, keepdim=True), known.std(1, keepdim=True, unbiased=False) + 1e-5


def normalize(window):
    """與 Kronos 相同的標準化與截斷。"""
    mean, std = scale_of(window)
    return ((window - mean) / std).clamp(-CLIP, CLIP)


def layers(inputs, outputs, dropout):
    """輸出從 0 開始，也就是還沒訓練時不修正起點。"""
    last = nn.Linear(HIDDEN, outputs)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return nn.Sequential(
        nn.Linear(inputs, HIDDEN), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(HIDDEN, HIDDEN), nn.GELU(), nn.Dropout(dropout), last,
    )  # fmt: skip


def pinball(quantiles, target):
    """quantiles：[…, 分位數]；target：[…]。回傳與 quantiles 同形狀的損失。"""
    tau = torch.tensor(TAUS, device=quantiles.device)
    gap = target[..., None] - quantiles
    return torch.maximum(tau * gap, (tau - 1) * gap)


def objective(quantiles, chance, y, trend, direction_weight):
    """整批樣本的損失：價格分位數損失加上趨勢交叉熵；還沒到期的目標不計。"""
    y, trend = torch.as_tensor(y), torch.as_tensor(trend)
    price = pinball(torch.as_tensor(quantiles), y.clamp(-OUTLIER, OUTLIER)).nanmean()
    known = trend.isfinite()
    direction = binary_cross_entropy(torch.as_tensor(chance)[known], trend[known])
    return (price + direction_weight * direction).item()


class Forecaster(nn.Module):
    def __init__(self, arm, model, base, prior, center, scale, opening, start=None, dropout=0.0, noise=0.0):
        """base：[市場, 目標, 分位數]；prior：[市場, 趨勢標籤] 訓練期比例；center、scale：特徵標準化。

        opening：相加後等於預期開盤跳空的特徵（1／0）。
        start：已訓練的 features 版；有提供時以它的預測取代 base 與 prior 作為起點。
        noise：訓練時加在標準化特徵上的雜訊，避免模型死記特徵的精確數值。
        """
        super().__init__()
        self.arm, self.noise, self.start = arm, noise, start and start.requires_grad_(False)
        width = 0
        if arm != "features":
            self.tokenizer, self.backbone = pretrained(model)
            width = self.backbone.d_model
            if arm == "scratch":
                self.backbone.apply(self.backbone._init_weights)
            self.norm = nn.LayerNorm(width)
        for name, value in dict(base=base, prior=prior, center=center, scale=scale, opening=opening).items():
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32))
        self.register_buffer("root", torch.tensor([d**0.5 for d, _ in TARGETS]), persistent=False)
        self.shape = base.shape[1:]
        tomorrow = np.r_[NEXT.repeat(self.shape[1]), np.tile(np.array(HORIZONS) == 1, 2)]
        self.register_buffer("tomorrow", torch.as_tensor(tomorrow), persistent=False)
        inputs = width + len(center) + len(base)
        self.near, self.later = (layers(inputs, int(part.sum()), dropout) for part in (tomorrow, ~tomorrow))

    def train(self, mode=True):
        """作為起點的 features 版固定不動，維持推論模式。"""
        super().train(mode)
        if self.start:
            self.start.eval()
        return self

    def encode(self, window, stamp, span):
        """每個視窗最後 span 根的隱狀態；編碼器是因果的，每根只看得到自己以前的資料。"""
        with torch.no_grad():
            tokens = self.tokenizer.encode(normalize(window), half=True)
        net = self.backbone
        with mixed(window.device.type):
            hidden = net.token_drop(net.embedding(list(tokens)) + net.time_emb(stamp))
            for layer in net.transformer:
                hidden = layer(hidden)
            hidden = net.norm(hidden)[:, -span:]
        return self.norm(hidden.float())

    def forward(self, window, stamp, x, market):
        """x：[視窗, span, 特徵]。回傳分位數 [視窗, span, 目標, 分位數] 與趨勢 logit [視窗, span, 標籤]。"""
        span, raw = x.shape[1], x
        x = ((x - self.center) / self.scale).clamp(-CLIP, CLIP)
        if self.training:
            x = x + self.noise * torch.randn_like(x)
        parts = [x, one_hot(market, len(self.base)).to(x.dtype)[:, None].expand(-1, span, -1)]
        if self.arm != "features":
            parts.insert(0, self.encode(window, stamp, span))
        joined = torch.cat(parts, dim=-1)
        out = joined.new_empty(*joined.shape[:-1], len(self.tomorrow))
        out[..., self.tomorrow], out[..., ~self.tomorrow] = self.near(joined), self.later(joined)
        size = self.shape[0] * self.shape[1]
        if self.start:
            quantiles, logits = self.start(window, stamp, raw, market)
        else:
            gap = (raw @ self.opening)[..., None] / self.root
            quantiles, logits = self.base[market][:, None] + gap[..., None], torch.logit(self.prior[market])[:, None]
        return quantiles + out[..., :size].unflatten(-1, self.shape), logits + out[..., size:]

    def groups(self, settings):
        """隔日、之後與 Kronos 編碼器分開設定學習率。"""
        later = [*self.later.parameters()]
        inner = [p for p in self.backbone.parameters() if p.requires_grad] if self.arm != "features" else []
        known = {id(p) for p in later + inner}
        rest = [p for p in self.parameters() if p.requires_grad and id(p) not in known]
        parts = dict(lr_head=rest, lr_later=later, lr_backbone=inner)
        return [dict(params=params, lr=settings[name]) for name, params in parts.items()]

    def loss(self, store, rows, allowed, settings):
        (window, stamp, x, market), y, trend, mask = store.batch(rows, settings["span"], allowed)
        quantiles, logits = self(window, stamp, store.at_various_times(x, settings["early"]), market)
        price = pinball(quantiles, y.clamp(-OUTLIER, OUTLIER)).mean(-1)
        price = price[..., NEXT].mean(-1) + price[..., ~NEXT].mean(-1)  # 隔日與之後各自平均
        direction = binary_cross_entropy_with_logits(logits, trend, reduction="none").mean(-1)
        return ((price + settings["direction_weight"] * direction) * mask).sum() / mask.sum()

    @torch.no_grad()
    def infer(self, window, stamp, x, market):
        """視窗最後一根的標準化分位數（已排序，避免交叉）與趨勢機率。"""
        self.eval()
        quantiles, logits = self(window, stamp, x, market)
        return quantiles[:, -1].sort(dim=-1).values.cpu().numpy(), torch.sigmoid(logits[:, -1]).cpu().numpy()

    def predict(self, store, rows):
        size = 8192 if self.arm == "features" else 512  # 編碼器每批太多會塞滿顯示卡，Windows 改用主記憶體後極慢
        parts = [self.infer(*store.batch(part)[0]) for part in np.array_split(rows, np.ceil(len(rows) / size))]
        return tuple(np.concatenate(p) for p in zip(*parts))

    def validate(self, store, rows, settings):
        return objective(*self.predict(store, rows), store.y[rows], store.trend[rows], settings["direction_weight"])


class Store:
    """兩個市場的行情與樣本，整份放在運算裝置上，視窗用索引取出。"""

    def __init__(self, panels, device):
        def join(key, dtype=None):
            return torch.as_tensor(np.concatenate([p[key] for p in panels]), dtype=dtype, device=device)

        self.device, self.columns = device, panels[0]["columns"]
        shift = np.cumsum([0] + [len(p["bars"]) for p in panels[:-1]])
        rise = np.cumsum([0] + [p["segment"][-1] + 1 for p in panels[:-1]])
        self.pos = np.concatenate([p["pos"] + s for p, s in zip(panels, shift)])
        self.segment = np.concatenate([p["segment"] + r for p, r in zip(panels, rise)])
        self.market = np.concatenate([np.full(len(p["pos"]), i) for i, p in enumerate(panels)])
        self.symbol = np.concatenate([p["symbols"][p["code"]] for p in panels])
        self.day, self.end, self.core, self.fund, self.vol, self.price, self.y, self.x, self.trend = (
            np.concatenate([p[k] for p in panels]) for k in ("day", "end", "core", "fund", "vol", "price", "y", "x", "trend")
        )
        row_at = np.full(len(self.segment), -1)
        row_at[self.pos] = np.arange(len(self.pos))
        self.on_device = dict(
            bars=join("bars"), stamps=join("stamps", torch.long), x=torch.as_tensor(self.x, device=device),
            y=join("y").nan_to_num(), trend=join("trend").nan_to_num(),
            row_at=torch.as_tensor(row_at, device=device), pos=torch.as_tensor(self.pos, device=device),
            market=torch.as_tensor(self.market, device=device), vol=join("vol"),
        )  # fmt: skip

    def earlier(self, x, before):
        """較早執行時看得到的輸入。before：在報價（quotes）、早開盤的市場開盤（opens）或其他市場收盤（closes）之前。"""
        names, x = list(self.columns), x.clone()
        if before != "quotes":
            x[..., [names.index(name) for name in OVERNIGHT]] = x[..., [names.index(f"{name}_before_{before}") for name in OVERNIGHT]]
        x[..., [names.index(name) for name in QUOTES]] = 0
        return x

    def at_various_times(self, x, shares):
        """訓練時模擬各種執行時間；shares：在什麼之前執行的樣本各占多少，其餘樣本在開盤前最後一刻執行。"""
        dice, start = torch.rand(x.shape[:-1], device=x.device), 0
        for before, share in shares.items():
            x = torch.where(((dice >= start) & (dice < start + share))[..., None], self.earlier(x, before), x)
            start += share
        return x

    def rewind(self, before):
        """全部樣本改成較早執行的情況。"""
        self.x = self.earlier(torch.as_tensor(self.x), before).numpy()
        self.on_device["x"] = self.earlier(self.on_device["x"], before)

    def members(self, pool):
        """core 是主要股票，funds 是 ETF，main 是兩者，wide 是全部的樣本。"""
        return dict(core=self.core, funds=self.fund, main=self.core | self.fund, wide=np.ones(len(self.core), bool))[pool]

    def before(self, cut, pool="core"):
        """訓練用：標籤在 cut 以前全部到期的樣本。"""
        return np.flatnonzero((self.day >= np.datetime64(CFG["train_from"])) & (self.end <= np.datetime64(cut)) & self.members(pool))

    def between(self, first, last, pool="core"):
        """檢查用：起點在 first～last 的樣本；沒有到期的目標是 NaN。"""
        return np.flatnonzero((self.day >= np.datetime64(first)) & (self.day <= np.datetime64(last)) & self.members(pool))

    def thin(self, rows, step):
        """每 step 個日期取一天。"""
        return rows[np.isin(self.day[rows], np.unique(self.day[rows])[::step])]

    def anchors(self, rows, span):
        """視窗 CONTEXT + span − 1 根都在同一段行情內的樣本。"""
        first = self.pos[rows] - (CONTEXT + span - 2)
        return rows[(first >= 0) & (self.segment[np.maximum(first, 0)] == self.segment[self.pos[rows]])]

    def allow(self, rows):
        """標記可用於訓練的樣本，視窗內其他期間的樣本不計分。"""
        mask = torch.zeros(len(self.pos), dtype=torch.bool, device=self.device)
        mask[torch.as_tensor(rows, device=self.device)] = True
        return mask

    def window(self, rows, before=CONTEXT, after=0):
        """樣本當日往前 before 根（含當日）到往後 after 根的位置、行情與時間。"""
        d = self.on_device
        at = d["pos"][torch.as_tensor(rows, device=self.device)][:, None]
        at = at + torch.arange(1 - before, after + 1, device=self.device)
        return at, d["bars"][at], d["stamps"][at]

    def batch(self, rows, span=1, allowed=None):
        """回傳模型輸入、價格目標、趨勢標籤與計分遮罩 [視窗, span]。"""
        d = self.on_device
        at, bars, stamps = self.window(rows, CONTEXT + span - 1)
        row = d["row_at"][at[:, -span:]]
        known = row >= 0
        row = row.clamp(min=0)
        mask = known if allowed is None else known & allowed[row]
        market = d["market"][torch.as_tensor(rows, device=self.device)]
        return (bars, stamps, d["x"][row], market), d["y"][row], d["trend"][row], mask
