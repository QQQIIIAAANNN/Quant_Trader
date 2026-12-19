from dataclasses import replace

import pandas as pd
import pytest

from quant_trader import cli
from quant_trader.backtest.allocation import passive_curve, period_stats
from quant_trader.backtest.flows import flow_features, study_flows
from quant_trader.data.chips import FLOW_COLUMNS
from quant_trader.models import Market, Regime


def test_passive_cash_cost_and_annual_rebalance():
    dates = pd.to_datetime(["2024-12-27", "2024-12-30", "2024-12-31", "2025-01-02"])
    prices = pd.DataFrame({"open": [10, 10, 15, 20], "close": [10, 15, 20, 10]}, index=dates)
    costs = {"commission": 0, "slippage": 0}
    def curve(weight):
        return passive_curve(prices, Market.US, 1000, weight, costs)

    assert curve(0).tolist() == [1000] * 4
    assert curve(.5).tolist() == [1000, 1250, 1500, 1130]
    assert curve(1).tolist() == [1000, 1500, 2000, 1000]
    stats = period_stats(curve(.5), curve(1), "Y")
    assert stats["positive"] == stats["beat"] == .5
    assert stats["beat_down"] == 1
    costs["slippage"] = .01
    assert curve(1).iloc[1] == pytest.approx(1000 + 99 * 5 - 9.9)
    with pytest.raises(ValueError):
        curve(1.1)
    prices.iloc[1, 0] = float("nan")
    assert curve(1).iloc[1] == 1000  # 缺開盤延後建倉
    assert curve(1).iloc[2] > 1000
    prices.iloc[1, 1] = float("nan")  # 缺收盤無法估值
    with pytest.raises(ValueError):
        curve(1)


def test_compare_command(monkeypatch, synthetic_raw, etf_profile, tmp_path):
    settings, universe = etf_profile
    settings["data"]["reports_dir"] = str(tmp_path)
    monkeypatch.setattr(cli, "load_profile", lambda profile: (settings, universe))
    monkeypatch.setattr(cli, "load_raw", lambda *args: synthetic_raw)
    cli.main(["compare"])
    summary = pd.read_csv(tmp_path / "etf_oos_compare.csv")
    assert len(summary) == 10
    for market in ["TW", "US"]:
        curves = pd.read_csv(tmp_path / f"etf_oos_compare_{market}_equity.csv")
        assert len(curves) == 500
        assert curves.active.nunique() > 1
        assert curves.etf_50.iloc[0] == curves.active.iloc[0]


def test_flow_lag_and_missing_sessions():
    volume = pd.Series([100, 200, 100, 100, 100])
    flows = pd.DataFrame({name: [1, 5, 100, 0, 1] for name in FLOW_COLUMNS})
    features = flow_features(flows.drop(index=2), volume, [2])
    assert features.iloc[2].tolist() == [.02] * 3
    assert features.drop(index=2).isna().all().all()


def test_flow_study_rank_and_next_open(synthetic_data):
    dataset, _ = synthetic_data
    data = dataset[Market.TW]
    dates = data.calendar[:8]
    bars, flows = {}, {}
    for i in range(3):
        bars[i] = pd.DataFrame({"open": 100, "close": 99 + i, "volume": 1000}, index=dates)
        flows[i] = pd.DataFrame({name: i - 1 for name in FLOW_COLUMNS}, index=dates)
    regime = pd.Series([Regime.RISK_ON] * len(dates), index=dates, dtype=object)
    data = replace(data, bars=bars, regime=regime)
    params = {"horizons": [1], "flow_windows": [1]}
    result = study_flows(data, flows, params, dates[0], dates[-1])
    assert len(result) == 3
    assert (result.rank_ic == 1).all() and (result.rank_days == 6).all()
    assert (result.buy_win == 1).all() and (result.n == 18).all()
    assert result.buy_return.tolist() == pytest.approx([.01] * 3)
    with pytest.raises(ValueError, match="FinMind"):
        study_flows(data, {}, params, dates[0], dates[-1])


def test_flows_command(monkeypatch, synthetic_raw, etf_profile, tmp_path):
    settings, universe = etf_profile
    settings["data"]["reports_dir"] = str(tmp_path)
    index = synthetic_raw.bars["0050.TW"].index
    synthetic_raw.flows["0050.TW"] = pd.DataFrame(10., index=index, columns=FLOW_COLUMNS)
    monkeypatch.setattr(cli, "load_profile", lambda profile: (settings, universe))
    monkeypatch.setattr(cli, "load_raw", lambda *args: synthetic_raw)
    cli.main(["--profile", "stocks", "flows"])
    summary = pd.read_csv(tmp_path / "stocks_oos_flows.csv")
    assert len(summary.signal.unique()) == 9
    assert set(summary.horizon) == {1, 5, 20}
    assert summary.rank_ic.isna().all()


def test_dashboard_rejects_mixed_benchmarks(tmp_path):
    from quant_trader.backtest.dashboard import write_dashboard

    dates = ["2025-01-02", "2025-01-03"]
    for profile in ("etf", "stocks"):
        prefix = f"{profile}_oos_compare"
        rows = []
        for market in ("TW", "US"):
            frame = pd.DataFrame({"etf_100": [100, 110], "etf_60": [100, 106], "active": [100, 99]}, index=dates)
            frame.to_csv(tmp_path / f"{prefix}_{market}_equity.csv", index_label="date")
            rows.extend(dict(start=dates[0], end=dates[1], market=market, strategy=k,
                             cagr=0., max_drawdown=0., sharpe=0.) for k in frame)
        pd.DataFrame(rows).to_csv(tmp_path / f"{prefix}.csv", index=False)
    dashboard = write_dashboard(tmp_path).read_text(encoding="utf-8")
    assert "__DATA__" not in dashboard and '"stocks":[100.0,99.0]' in dashboard
    folder = tmp_path / "validation"
    folder.mkdir()
    variants = pd.DataFrame([dict(period="out_of_sample", market=m, variant="full", cagr=0., max_drawdown=0.,
                                  sharpe=0.) for m in ("TW", "US")])
    variants.to_csv(folder / "ablation.csv", index=False)
    assert '"ablation":[' in write_dashboard(tmp_path).read_text(encoding="utf-8")
    variants.assign(sharpe=1.).to_csv(folder / "ablation.csv", index=False)
    with pytest.raises(ValueError, match="訊號拆解不一致"):
        write_dashboard(tmp_path)
    frame.loc[dates[1], "etf_60"] = 150
    frame.to_csv(tmp_path / "stocks_oos_compare_TW_equity.csv", index_label="date")
    with pytest.raises(ValueError, match="基準不一致"):
        write_dashboard(tmp_path)
