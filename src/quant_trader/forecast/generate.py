"""生成式 Kronos：把 K 線當成 token 逐根抽樣，用多條未來路徑估計分位數與趨勢機率。

這是 Kronos 原本的用法，作為直接輸出分位數版本的對照；微調目標是未來 K 線 token 的交叉熵。
"""

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy, scaled_dot_product_attention

from quant_trader.forecast.network import TAUS, mixed, normalize, pretrained, scale_of
from quant_trader.forecast.panel import CLOSES, CONTEXT, LAST, PRICE_COLUMNS, TARGETS

PATHS = 64
SEQUENCES = 2048  # 同時抽樣的路徑數，受顯示卡記憶體限制


class Attention:
    """單層注意力的鍵值快取；逐根生成時不必重算整個視窗。"""

    def __init__(self, layer, length):
        self.layer, self.length, self.used, self.keys, self.values = layer, length, 0, None, None

    def _heads(self, x):
        return x.unflatten(-1, (self.layer.n_heads, self.layer.head_dim)).transpose(1, 2)

    def _rotate(self, x, start):
        rotary = self.layer.rotary
        at = torch.arange(start, start + x.shape[-2], device=x.device, dtype=rotary.inv_freq.dtype)
        angle = torch.outer(at, rotary.inv_freq).repeat(1, 2)
        return (x * angle.cos() + rotary._rotate_half(x) * angle.sin()).to(x.dtype)

    def append(self, x):
        keys = self._rotate(self._heads(self.layer.k_proj(x)), self.used)
        values = self._heads(self.layer.v_proj(x))
        if self.keys is None:
            shape = (*keys.shape[:2], self.length, keys.shape[-1])
            self.keys, self.values = keys.new_empty(shape), values.new_empty(shape)
        until = self.used + x.shape[1]
        self.keys[:, :, self.used : until], self.values[:, :, self.used : until] = keys, values
        self.used = until

    def attend(self, x):
        """x 的最後一根對齊快取的最後一根，每根只看得到自己以前的內容。"""
        query = self._rotate(self._heads(self.layer.q_proj(x)), self.used - x.shape[1])
        keys, values = self.keys[:, :, : self.used], self.values[:, :, : self.used]
        out = scaled_dot_product_attention(query, keys, values, is_causal=x.shape[1] > 1)
        return self.layer.out_proj(out.transpose(1, 2).flatten(2))

    def repeat(self, times):
        self.keys, self.values = (t.repeat_interleave(times, 0) for t in (self.keys, self.values))


class Memory:
    """Kronos 逐根推論的狀態；計算與上游模型訓練時的前向相同，只是不套用 dropout。"""

    def __init__(self, net, length):
        self.net = net
        self.layers = [Attention(block.self_attn, length) for block in net.transformer]
        self.cross = Attention(net.dep_layer.cross_attn, length)

    def read(self, first, second, stamp):
        """讀入新的 K 線 token，回傳這些位置的隱狀態。"""
        x = self.net.embedding([first, second]) + self.net.time_emb(stamp)
        for block, memory in zip(self.net.transformer, self.layers):
            inner = block.norm1(x)
            memory.append(inner)
            x = x + memory.attend(inner)
            x = x + block.ffn(block.norm2(x))
        hidden = self.net.norm(x)
        self.cross.append(hidden)
        return hidden

    def second_logits(self, hidden, first):
        """已知下一根的粗 token，預測細 token。"""
        out = self.cross.attend(self.net.embedding.emb_s1(first))
        return self.net.head.cond_forward(self.net.dep_layer.norm(hidden + out))

    def repeat(self, times):
        for memory in (*self.layers, self.cross):
            memory.repeat(times)


def draw(logits):
    return torch.multinomial(logits[:, -1].float().softmax(-1), 1)


class Generator(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.tokenizer, self.backbone = pretrained(name)

    def train(self, mode=True):
        super().train(mode)
        self.tokenizer.eval()
        return self

    def groups(self, lr_head, lr_backbone):
        return [dict(params=self.backbone.parameters(), lr=lr_backbone)]

    def tokens(self, store, rows):
        """樣本前 CONTEXT 根與後 LAST 根的 token；只用前段的平均與標準差。"""
        _, window, stamp = store.window(rows, after=LAST)
        with torch.no_grad(), mixed(store.device):
            return *self.tokenizer.encode(normalize(window), half=True), stamp

    def loss(self, store, rows, allowed, settings):
        """只計算未來 LAST 根的交叉熵，與推論時要預測的位置相同。"""
        first, second, stamp = self.tokens(store, rows)
        with mixed(store.device):
            a, b = self.backbone(first[:, :-1], second[:, :-1], stamp[:, :-1], use_teacher_forcing=True, s1_targets=first[:, 1:])
        return self._entropy(a, first) + self._entropy(b, second)

    @staticmethod
    def _entropy(logits, tokens):
        return cross_entropy(logits[:, CONTEXT - 1 :].flatten(0, 1).float(), tokens[:, CONTEXT:].flatten())

    @torch.no_grad()
    def validate(self, store, rows, settings, size=512):
        self.eval()
        total = 0.0
        for part in np.array_split(rows, np.ceil(len(rows) / size)):
            first, second, stamp = self.tokens(store, part)
            with mixed(store.device):
                memory = Memory(self.backbone, CONTEXT + LAST)
                hidden = memory.read(first[:, :-1], second[:, :-1], stamp[:, :-1])
                a, b = self.backbone.head(hidden), memory.second_logits(hidden, first[:, 1:])
            total += (self._entropy(a, first) + self._entropy(b, second)).item() * len(part)
        return dict(val=total / len(rows))

    @torch.no_grad()
    def sample(self, window, stamp, paths=PATHS):
        """window：前 CONTEXT 根；stamp：另含未來 LAST 根。回傳 [視窗, 路徑, LAST, 開高低收]。"""
        self.eval()
        with mixed(window.device.type):
            tokens = self.tokenizer.encode(normalize(window), half=True)
            memory = Memory(self.backbone, CONTEXT + LAST)
            hidden = memory.read(*tokens, stamp[:, :CONTEXT])[:, -1:].repeat_interleave(paths, 0)
            memory.repeat(paths)
            drawn = [[t.repeat_interleave(paths, 0)] for t in tokens]
            for i in range(CONTEXT, CONTEXT + LAST):
                first = draw(self.backbone.head(hidden))
                second = draw(memory.second_logits(hidden, first))
                drawn[0].append(first)
                drawn[1].append(second)
                hidden = memory.read(first, second, stamp[:, i : i + 1].repeat_interleave(paths, 0))
        mean, std = scale_of(window)
        bars = self.tokenizer.decode([torch.cat(t, 1) for t in drawn], half=True).unflatten(0, (-1, paths))
        price = (bars * std[:, None] + mean[:, None])[..., : len(PRICE_COLUMNS)]
        # token 還原價和實際價有落差；以還原後的當日收盤對齊實際收盤，避免這個落差混進預測
        return price[:, :, CONTEXT:] * (window[:, -1, 3][:, None] / price[:, :, CONTEXT - 1, 3])[..., None, None]

    def predict(self, store, rows):
        """回傳標準化分位數，以及上漲機率與預期報酬（後者只用來排序）。"""
        torch.manual_seed(0)
        quantiles, chance = [], []
        scale = torch.tensor([d**0.5 for d, _ in TARGETS], device=store.device)
        at = tuple(torch.tensor(i) for i in zip(*((d - 1, PRICE_COLUMNS.index(f)) for d, f in TARGETS)))
        taus = torch.tensor(TAUS, device=store.device)
        for part in np.array_split(rows, np.ceil(len(rows) * PATHS / SEQUENCES)):
            _, window, stamp = store.window(part, after=LAST)
            close = window[:, CONTEXT - 1, 3][:, None, None]
            vol = store.on_device["vol"][torch.as_tensor(part, device=store.device)][:, None, None]
            price = self.sample(window[:, :CONTEXT], stamp)[:, :, at[0], at[1]]
            move = (price.clamp(min=0.01 * close) / close).log() / vol
            quantiles.append((move / scale).quantile(taus, dim=1).permute(1, 2, 0).cpu().numpy())
            ahead = move[:, :, CLOSES]
            chance.append(torch.cat([(ahead > 0).float().mean(1), (ahead * vol).mean(1)], 1).cpu().numpy())
        return np.concatenate(quantiles), np.concatenate(chance)
