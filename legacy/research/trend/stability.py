"""拆分時段與每五日輪替起點，檢查避險期三大法人訊號的穩定性。"""
import pandas as pd

from quant_trader.backtest.dataset import build_dataset, load_raw, snapshot_end
from quant_trader.backtest.flows import flow_features
from quant_trader.models import Market, Regime
from research.trend.fundamentals import SETTINGS, UNIVERSE
from research.trend.evaluate import OUT


def daily_spreads(data, flows, start, end, horizon=5):
    calendar = data.calendar
    calendar = calendar[(calendar >= pd.Timestamp(start)) & (calendar <= pd.Timestamp(end))]
    returns = {}
    features = {}
    for ticker, bars in data.bars.items():
        ratio = flow_features(flows[ticker], bars.volume, [5])
        features[ticker] = ratio.reindex(calendar)
        returns[ticker] = bars.close.reindex(calendar).shift(-horizon) / bars.open.reindex(calendar).shift(-1) - 1
    returns = pd.DataFrame(returns)
    rows = []
    for name in next(iter(features.values())).columns:
        score = pd.DataFrame({k: f[name] for k, f in features.items()})
        market = returns.where(score.notna()).mean(axis=1)
        bought = returns.where(score > 0).mean(axis=1)
        rows.append(pd.DataFrame({"signal": name, "spread": bought - market,
                                  "phase": pd.RangeIndex(len(calendar)) % horizon,
                                  "risk_off": data.regime.reindex(calendar) == Regime.RISK_OFF},
                                 index=calendar))
    return pd.concat(rows).dropna()


def main():
    raw = load_raw(SETTINGS, UNIVERSE, snapshot_end(SETTINGS))
    data = build_dataset(raw, SETTINGS, UNIVERSE)[Market.TW]
    result = []
    for start, end in [("2017-01-01", "2021-12-31"), ("2022-01-01", "2026-11-30")]:
        frame = daily_spreads(data, raw.flows, start, end)
        for name, group in frame[frame.risk_off].groupby("signal"):
            phases = group.groupby("phase").spread.mean()
            result.append(dict(start=start, end=end, signal=name, days=len(group), spread=group.spread.mean(),
                               positive_phases=(phases > 0).sum(), phases=len(phases),
                               min_phase=phases.min(), max_phase=phases.max()))
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(result)
    table.to_csv(OUT / "flow_stability.csv", index=False)
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
