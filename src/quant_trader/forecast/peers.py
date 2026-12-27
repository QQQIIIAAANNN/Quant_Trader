"""由其他股票（含大盤）開盤前的報價，推估這一檔的開盤跳空。

過去一年各股的實際跳空可以分解成少數共同因子：先用當天有報價的股票反推因子，再換算到每一檔。
"""

import numpy as np
import pandas as pd

WINDOW, REFRESH = 250, 5  # 用多少個交易日的跳空估計因子、每幾天重估一次
FACTORS, NOISE = 10, 40  # 因子個數；其後這麼多個成分的平均強度當作雜訊
MIN_GAPS, MIN_QUOTES = 60, 20  # 跳空紀錄太少的股票不推估；報價紀錄太少的，誤差取其他股票的中位數
LIMIT = 3.0  # 估計因子時，離群的跳空截斷在平常幅度的幾倍；當天的報價放寬一倍
NEWS, ROUNDS = 1.5, 4  # 當天的報價偏離共同走勢超過平常的幾倍，就按倍數降低權重；反覆推估幾次


def usual(moves):
    """各股漲跌幅度的方均根。"""
    return np.sqrt(np.nansum(moves**2, axis=0) / np.maximum(np.isfinite(moves).sum(axis=0), 1))


def structure(gaps, quotes):
    """每檔平常的跳空幅度、對各因子的反應，與報價中因子無法說明的變異（個別消息加上報價誤差）。"""
    limit = LIMIT * usual(gaps)
    gaps = gaps.clip(-limit, limit)
    size = usual(gaps)
    size = np.where((np.isfinite(gaps).sum(axis=0) >= MIN_GAPS) & (size > 0), size, np.nan)
    scaled = np.nan_to_num(gaps / size)
    strength, days = np.linalg.eigh(scaled @ scaled.T / len(gaps))
    noise, strength = strength[-FACTORS - NOISE : -FACTORS].mean(), strength[-FACTORS:]
    loading = scaled.T @ days[:, -FACTORS:] / len(gaps) ** 0.5 * np.sqrt((1 - noise / strength).clip(0))
    own = (1 - (loading**2).sum(axis=1)).clip(0.05)
    miss = ((quotes - gaps) / size).clip(-LIMIT, LIMIT)
    error = pd.Series(usual(miss) ** 2).where(np.isfinite(miss).sum(axis=0) >= MIN_QUOTES)
    return size, loading, own + error.fillna(error.median()).to_numpy()


def project(quotes, loading, unexplained):
    """由當天的報價反推因子，再換算到每一檔；有報價的股票排除自己，之後才能和自己的報價合併。

    偏離共同走勢太多的多半是個別消息，降低它的權重再推估一次。
    """
    has = np.isfinite(quotes) & np.isfinite(unexplained)
    seen, mine, expected = quotes[has], loading[has], unexplained[has]
    variance = expected
    for _ in range(ROUNDS):
        weighted = mine / variance[:, None]
        spread = np.linalg.inv(np.eye(FACTORS) + weighted.T @ mine)
        factors = spread @ (weighted.T @ seen)
        away = np.abs(seen - mine @ factors) / np.sqrt(expected)
        variance = expected * np.maximum(away / NEWS, 1)
    implied, leverage = loading @ factors, ((mine @ spread) * weighted).sum(axis=1)
    implied[has] = (implied[has] - leverage * seen) / (1 - leverage)
    return implied


def peer_moves(gaps, quotes):
    """每一檔依其他股票的報價推估的跳空；沒有任何報價的日子是 NaN。

    兩張表都是 [交易日, 股票] 的對數漲跌，第 t 日的推估只用 t 日以前的跳空。
    """
    actual, quoted = (table.to_numpy(np.float32) for table in (gaps, quotes.reindex_like(gaps)))
    out = np.full(actual.shape, np.nan, np.float32)
    for start in range(WINDOW, len(actual), REFRESH):
        past, ahead = slice(start - WINDOW, start), quoted[start : start + REFRESH]
        if not np.isfinite(ahead).any():
            continue
        size, loading, unexplained = structure(actual[past], quoted[past])
        for day, today in enumerate((ahead / size).clip(-2 * LIMIT, 2 * LIMIT), start):
            if np.isfinite(today).any():
                out[day] = size * project(today, loading, unexplained)
    return pd.DataFrame(out, gaps.index, gaps.columns)
