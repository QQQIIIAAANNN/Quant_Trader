"""固定規則純多頭研究。各組從同一日開始，每期最多三檔，空位持現。"""
import numpy as np
import pandas as pd

from quant_trader.backtest.allocation import passive_curve
from quant_trader.backtest.metrics import cagr, max_drawdown, sharpe
from research.trend.fundamentals import quality
from research.trend.panel import END, Market, MissingQuote, PARAMS, SETTINGS, observations, prices, resolve_path, trade

OUT = resolve_path("reports/trend")


def select(frame, score="score"):
    return (frame.sort_values(["date", score, "symbol"], ascending=[True, False, True])
            .groupby("date").head(PARAMS["slots"]))


def portfolio(market, rounds, picks, bars, capital):
    by_date = {date: group for date, group in picks.groupby("date")}
    history = {rounds[0][0]: capital}
    completed = []
    for dates in rounds:
        group = by_date.get(dates[0])
        budget = capital / PARAMS["slots"]
        curve = pd.Series(capital, index=dates[1:], dtype=float)
        if group is not None:
            for row in group.itertuples():
                window = bars[row.symbol].reindex(dates[1:])
                first, last = window.open.iloc[0], window.close.iloc[-1]
                if window.volume.iloc[0] <= 0 or window.volume.iloc[-1] <= 0:
                    raise MissingQuote(f"{row.symbol} {dates[1]}～{dates[-1]} 買賣日無成交量")
                qty, paid, proceeds = trade(market, budget, first, last)
                if not qty:
                    continue
                curve += qty * window.close.ffill().fillna(first) - paid
                curve.iloc[-1] += proceeds - qty * last
                completed.append(dict(date=row.date, symbol=row.symbol, net=proceeds/paid-1,
                                      benchmark=row.benchmark))
        capital = curve.iloc[-1]
        history.update(curve.to_dict())
    return pd.Series(history), pd.DataFrame(completed, columns=["date", "symbol", "net", "benchmark"])


def compare(market, start, end, tag, predictions=None):
    frame, rounds = observations(market, start, end)
    bars = {s: prices(s) for s in frame.symbol.unique()}
    initial = SETTINGS["capital"][market.value.lower()]["initial"]
    frame["quality"] = False
    for symbol, part in frame.groupby("symbol"):
        frame.loc[part.index, "quality"] = quality(symbol, part.date).to_numpy()
    variants = {"momentum": select(frame[frame.trend]),
                "fundamental": select(frame[frame.trend & frame.quality])}
    if predictions is not None:
        keys = ["symbol", "date"]
        cols = [c for c in predictions if c.startswith("Kronos-base_r")]
        pred = predictions.loc[predictions.market == market.value, keys + ["end", "net"] + cols]
        frame = frame.merge(pred, on=keys, how="outer", validate="one_to_one", suffixes=("", "_pred"))
        if not frame.end.eq(frame.end_pred).all() or not np.allclose(frame.net, frame.net_pred):
            raise ValueError("預測與目前快照或持有期不同，請重跑 tune")
        if not cols or frame[cols].isna().any().any():
            raise ValueError("模型預測缺漏")
        for column in cols:
            variants[column] = select(frame[frame.trend], column)
            variants[column + "_70"] = select(frame[frame.trend & (frame[column] >= PARAMS["threshold"])], column)
            variants[column + "_fund"] = select(frame[frame.trend & frame.quality], column)
    benchmark = SETTINGS["backtest"]["benchmarks"][market.value]
    index = rounds[0].append([r[1:] for r in rounds[1:]])
    reference = passive_curve(prices(benchmark).loc[index], market, initial, 1., SETTINGS["costs"][market.value.lower()])
    curves = {"benchmark": reference}
    rows = []
    trades = []
    for name, picks in variants.items():
        curves[name], fills = portfolio(market, rounds, picks, bars, initial)
        trades.append(fills.assign(strategy=name))
        rows.append(dict(strategy=name, trades=len(fills), active_rounds=fills.date.nunique(),
                         slots_used=len(fills) / (len(rounds)*PARAMS["slots"]),
                         hit=(fills.net > 0).mean(), beat=(fills.net > fills.benchmark).mean(),
                         avg_net=fills.net.mean()))
    stats = pd.DataFrame(rows).set_index("strategy").reindex(curves)
    for name, curve in curves.items():
        stats.loc[name, ["cagr", "drawdown", "sharpe"]] = [cagr(curve), max_drawdown(curve), sharpe(curve)]
    pd.DataFrame(curves).to_csv(OUT / f"{tag}_{market.value}_equity.csv", index_label="date")
    completed = [df for df in trades if len(df)]
    records = pd.concat(completed) if completed else trades[0]
    records.to_csv(OUT / f"{tag}_{market.value}_trades.csv", index=False)
    return stats.reset_index().assign(market=market.value, period=tag, start=index[0], end=index[-1],
                                      rounds=len(rounds), universe_hit=(frame.net > 0).mean())


def calibration(predictions):
    rows = []
    for market, frame in predictions.groupby("market"):
        for name in [c for c in frame if c.startswith("Kronos-base_r")]:
            actual = frame.net > 0
            high = frame[name] >= PARAMS["threshold"]
            rows.append(dict(market=market, model=name, n=len(frame), base=actual.mean(),
                             hit=((frame[name] >= .5) == actual).mean(),
                             brier=((frame[name] - actual.astype(float))**2).mean(),
                             selected=high.sum(), coverage=high.mean(), precision=actual[high].mean()))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tables = [compare(m, *SETTINGS["backtest"]["out_of_sample"], "oos") for m in Market]
    predictions = pd.read_csv(OUT / "predictions.csv", parse_dates=["date", "end"])
    for market in Market:
        tables.append(compare(market, PARAMS["validation_start"], END, "post", predictions))
    summary = pd.concat(tables)
    summary.to_csv(OUT / "summary.csv", index=False)
    scores = calibration(predictions)
    scores.to_csv(OUT / "calibration.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(scores.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
