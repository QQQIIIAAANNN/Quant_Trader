"""較長期間的基本面篩選檢驗，每一訊號日先在股票池內等權平均。"""
import pandas as pd

from research.trend.evaluate import OUT
from research.trend.fundamentals import quality
from research.trend.panel import Market, PARAMS, SETTINGS, observations


def study(frame):
    frame = frame.copy()
    frame["passed"] = False
    for symbol, part in frame.groupby("symbol"):
        frame.loc[part.index, "passed"] = quality(symbol, part.date).to_numpy()
    all_days = frame.groupby("date").net.mean()
    subset = frame[frame.passed]
    selected = subset.groupby("date").net.mean()
    return dict(n=len(frame), passing=len(subset), dates=len(all_days), paired=len(selected),
                all_net=all_days.loc[selected.index].mean(), selected_net=selected.mean(),
                spread=(selected - all_days.loc[selected.index]).mean())


def main():
    rows = []
    for market in Market:
        for h in PARAMS["quality"]["horizons"]:
            frame, _ = observations(market, *SETTINGS["backtest"]["out_of_sample"], horizon=h)
            rows.append(dict(market=market.value, horizon=h, **study(frame)))
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "long_term.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
