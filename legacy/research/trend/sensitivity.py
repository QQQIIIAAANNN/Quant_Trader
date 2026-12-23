"""固定動能規則，只改換倉起點，檢驗結果對交易日期的依賴。"""
import pandas as pd

from quant_trader.backtest.metrics import cagr, max_drawdown
from research.trend.evaluate import OUT, select, portfolio
from research.trend.panel import Market, MissingQuote, PARAMS, SETTINGS, observations, prices


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    start, end = SETTINGS["backtest"]["out_of_sample"]
    rows = []
    for m in Market:
        index = prices("SPY" if m == Market.US else "_TWII").loc[start:end].index
        capital = SETTINGS["capital"][m.value.lower()]["initial"]
        for offset, first in enumerate(index[:PARAMS["horizon"]]):
            try:
                frame, rounds = observations(m, first, end)
                bars = {s: prices(s) for s in frame.symbol.unique()}
                curve, trades = portfolio(m, rounds, select(frame[frame.trend]), bars, capital)
            except MissingQuote as exc:
                rows.append(dict(market=m.value, offset=offset, missing=str(exc)))
                continue
            rows.append(dict(market=m.value, offset=offset, trades=len(trades),
                             hit=(trades.net > 0).mean(), cagr=cagr(curve), drawdown=max_drawdown(curve)))
    data = pd.DataFrame(rows)
    data.to_csv(OUT / "sensitivity.csv", index=False)
    print(data.groupby("market")[["hit", "cagr", "drawdown"]].agg(["min", "median", "max"]).round(4).to_string())


if __name__ == "__main__":
    main()
