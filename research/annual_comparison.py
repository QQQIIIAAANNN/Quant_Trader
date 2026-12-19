"""從報告內的逐年報酬重算完整樣本外年度比較。無日內資訊。"""
from pathlib import Path

import pandas as pd

from quant_trader.config import load_profile

ROOT = Path(__file__).resolve().parents[1]


def annual_returns(profile):
    text = (ROOT / "docs" / f"backtest_{profile}.md").read_text(encoding="utf-8")
    table = text.split("**逐年報酬（%）**")[1].strip().split("\n\n")[0]
    rows = [line.strip("|").replace("−", "-").split("|") for line in table.splitlines()]
    years = [2000 + int(year) for year in rows[0][1:]]
    return pd.DataFrame({r[0].strip(): [float(x) / 100 for x in r[1:]] for r in rows[2:]}, index=years)


def compare_years():
    settings, _ = load_profile("etf")
    start, end = map(pd.Timestamp, settings["backtest"]["out_of_sample"])
    years = range(start.year + (not start.is_year_start), end.year + int(end.is_year_end))
    etf, stocks = (annual_returns(profile).loc[list(years)] for profile in ["etf", "stocks"])
    rows = []
    for label, symbol in [("台 策略", "0050"), ("美 策略", "SPY")]:
        base = etf[symbol]
        variants = {f"ETF {w}%": base * (w / 100) for w in settings["research"]["etf_weights_pct"]}
        variants.update(active_etf=etf[label], active_stocks=stocks[label])
        for name, returns in variants.items():
            rows.append({
                "benchmark": symbol, "strategy": name,
                "cagr": (1 + returns).prod() ** (1 / len(years)) - 1,
                "worst_year": returns.min(), "positive": (returns > 0).sum(),
                "beat_etf": (returns > base).sum(), "years": len(years),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(compare_years().round(4).to_string(index=False))
