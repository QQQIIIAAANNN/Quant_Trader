"""Kronos-base 的 CPU 推論。相同視窗只計算一次歷史前綴，保留逐路徑抽樣。"""

import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention


def _heads(attn, x):
    return x.reshape(*x.shape[:2], attn.n_heads, attn.head_dim).transpose(1, 2)


def _step(layer, x, cache):
    """第一步使用完整因果遮罩。後續只計算最後一個 token，它可以看所有既有位置。"""
    a = layer.self_attn
    z = layer.norm1(x)
    q, k, v = (_heads(a, projection(z)) for projection in (a.q_proj, a.k_proj, a.v_proj))
    if cache is None:
        q, k = a.rotary(q, k)
    else:
        old_k, old_v = cache
        cos, sin = a.rotary._update_cos_sin_cache(q, old_k.size(2) + 1)
        def rotate(t):
            return t * cos[:, :, -1:] + a.rotary._rotate_half(t) * sin[:, :, -1:]
        q, k = rotate(q), rotate(k)
        k = torch.cat([old_k.expand(len(x), -1, -1, -1), k], dim=2)
        v = torch.cat([old_v.expand(len(x), -1, -1, -1), v], dim=2)
    h = scaled_dot_product_attention(q, k, v, is_causal=cache is None)
    x = x + a.out_proj(h.transpose(1, 2).reshape_as(x))
    return x + layer.ffn(layer.norm2(x)), (k, v)


def _transform(layers, x, states):
    for idx, layer in enumerate(layers):
        x, states[idx] = _step(layer, x, states[idx])
    return x


def _secondary(model, context, pre, history):
    """上游 cross-attention 的 query 長度是 1，RoPE 角度為零。"""
    a = model.dep_layer.cross_attn
    q = _heads(a, a.q_proj(model.embedding.emb_s1(pre)))
    k, v = (_heads(a, proj(context)) for proj in (a.k_proj, a.v_proj))
    if history is not None:
        k, v = (torch.cat([old.expand(len(pre), -1, -1, -1), new], dim=2)
                for old, new in zip(history, (k, v)))
    out = scaled_dot_product_attention(q, k, v)
    last = context[:, -1:] + a.out_proj(out.transpose(1, 2).reshape(len(pre), 1, -1))
    return model.head.cond_forward(model.dep_layer.norm(last))[:, 0], (k, v)


@torch.inference_mode()
def sample_bars(predictor, window, stamps, future, samples):
    from model.kronos import calc_time_stamps, sample_from_logits

    model, tokenizer = predictor.model, predictor.tokenizer
    if model.training or tokenizer.training or len(window) + len(future) > predictor.max_context:
        raise ValueError("需使用 eval 模式，且整段不得超過模型上下文")
    amount = window.volume * window[predictor.price_cols].mean(axis=1)
    x = window.assign(amount=amount).to_numpy(dtype=np.float32)
    mean, std = x.mean(axis=0), x.std(axis=0) + 1e-5
    values = torch.from_numpy(np.clip((x - mean) / std, -predictor.clip, predictor.clip))[None]
    tokens = tokenizer.encode(values, half=True)
    times = [torch.tensor(calc_time_stamps(t).values, dtype=torch.float32)[None] for t in (stamps, future)]
    history = None
    states = [None] * len(model.transformer)
    generated = []
    for i in range(len(future)):
        stamp = times[0] if i == 0 else times[1][:, i - 1:i]
        inputs = tokens if i == 0 else generated[-1]
        hidden = model.embedding(inputs) + model.time_emb(stamp)
        context = model.norm(_transform(model.transformer, hidden, states))
        logits = model.head(context[:, -1]).expand(samples, -1)
        pre = sample_from_logits(logits, top_k=0, top_p=.9)
        logits, history = _secondary(model, context, pre, history)
        post = sample_from_logits(logits, top_k=0, top_p=.9)
        generated.append((pre, post))

    decoder_states = [None] * len(tokenizer.decoder)
    decoded = []
    for pair in [tokens, *generated]:
        hidden = tokenizer.post_quant_embed(tokenizer.indices_to_bits(pair, half=True))
        decoded.append(_transform(tokenizer.decoder, hidden, decoder_states))
    bars = tokenizer.head(torch.cat(decoded[1:], dim=1))[:, :, :4].numpy()
    return bars * std[:4] + mean[:4]


def sample_paths(predictor, window, stamps, future, samples):
    return sample_bars(predictor, window, stamps, future, samples)[:, :, 3]
