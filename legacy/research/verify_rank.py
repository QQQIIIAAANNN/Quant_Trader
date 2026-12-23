"""現行月選股的驗證：用模擬盤帳戶程式重播歷史，並檢定超額報酬。

    python -m research.verify_rank TW US
"""

import argparse

import numpy as np
import pandas as pd

from quant_trader.backtest.periods import PERIODS
from quant_trader.config import CONFIG_DIR, load_yaml
from quant_trader.execution import paper_rank
from quant_trader.strategy.ranking import combine
from research.factors import backtest, measure, prepare, top_picks

BLOCK = 12  # 重抽以 12 個月為一段，保留報酬的連續性
DRAWS = 5000


def replay(market, cfg, ctx, picks):
    """整股、最低手續費、現金餘額都照模擬盤；訊號日用回測的月底。"""
    ends = set(ctx["ends"])
    paper_rank.is_month_end = lambda day, _: day in ends
    closes = {s: ctx["close"][s] for s in ctx["close"]}
    closes[paper_rank.BENCHMARK[market]] = ctx["p"]["benchmark"]
    days = ctx["close"].index
    first = max(ctx["floor"], pd.Timestamp(PERIODS["IS"][0]))
    account = paper_rank.new_account(cfg, market)
    paper_rank.advance(account, cfg, market, days[days >= first], closes, lambda day: picks[day])
    history = pd.DataFrame(account["history"])
    return pd.Series(history.equity.to_numpy(), index=pd.to_datetime(history.day))


def excess(equity, base, period, floor):
    """每月對數超額報酬：年化平均、t 值、區段重抽的 95% 區間。"""
    start = max(pd.Timestamp(period[0]), floor)
    both = pd.concat([equity, base], axis=1, sort=True).loc[start : period[1]].dropna()
    monthly = np.log(both).resample("ME").last().diff().dropna()
    gap = (monthly.iloc[:, 0] - monthly.iloc[:, 1]).to_numpy()
    rng = np.random.default_rng(0)
    starts = rng.integers(0, len(gap), (DRAWS, int(np.ceil(len(gap) / BLOCK))))
    index = (starts[:, :, None] + np.arange(BLOCK)).reshape(DRAWS, -1)[:, : len(gap)] % len(gap)
    low, high = np.percentile(gap[index].mean(axis=1) * 12, [2.5, 97.5])
    t = gap.mean() / gap.std(ddof=1) * np.sqrt(len(gap))
    return dict(months=len(gap), annual=gap.mean() * 12, t=t, low=low, high=high)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("markets", nargs="*", default=["TW", "US"])
    cfg = load_yaml(CONFIG_DIR / "settings_rank.yaml")
    cfg["costs"] = load_yaml(CONFIG_DIR / "settings.yaml")["costs"]
    for market in parser.parse_args().markets:
        ctx = prepare(market)
        close, mask, ends = ctx["close"], ctx["mask"], ctx["ends"]
        score = combine([ctx["singles"][x] for x in cfg["indicators"][market]], mask)
        picks = top_picks(score, mask, ends, n=cfg["top"])
        curves = {
            "回測": backtest(picks, close, *ctx["costs"]),
            "模擬盤重播": replay(market, cfg, ctx, picks),
            "ETF": ctx["p"]["benchmark"].loc[ctx["floor"] :],
            "同池等權": backtest(top_picks(close, mask, ends, n=None), close, *ctx["costs"]),
        }
        rows = {
            name: {f"{p}_{k}": v for p, span in PERIODS.items() for k, v in measure(c, span, ctx["floor"]).items()}
            for name, c in curves.items()
        }
        print(market, cfg["indicators"][market])
        print(pd.DataFrame(rows).T.round(3).to_string())
        spans = {"IS": PERIODS["IS"], "OOS": PERIODS["OOS"], "全期": (PERIODS["IS"][0], PERIODS["holdout"][1])}
        tests = {
            (label, base): excess(curves["回測"], curves[base], span, ctx["floor"])
            for label, span in spans.items()
            for base in ("ETF", "同池等權")
        }
        print(pd.DataFrame(tests).T.round(3).to_string())


if __name__ == "__main__":
    main()
