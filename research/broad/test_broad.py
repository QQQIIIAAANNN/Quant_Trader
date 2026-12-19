from datetime import date

import numpy as np
import pandas as pd
import pytest

from quant_trader.backtest.dataset import _chain_series
from quant_trader.config import load_profile, market_of, tradable_tickers
from quant_trader.data.broad import load_panels
from quant_trader.models import Market
from research.broad.rotation import SPEC, analyze, sector_panel, study
from research.broad.snapshot import audit, prepare
from research.broad.universe import CFG, FUNDS, america, choose, taiwan


def test_research_pool_both_markets_and_default_unchanged():
    regular = load_profile("stocks")
    assert len(tradable_tickers(regular[1])) == 18
    settings, u = load_profile("broad")
    assert regular[0]["technical"] == settings["technical"]
    symbols = tradable_tickers(u)
    assert {"NVDA", "AAPL", "BRK-B", "2330.TW", "2454.TW"} <= set(symbols)
    assert any(s.endswith(".TWO") for s in symbols)
    for m in Market:
        c = u["coverage"][m.value]
        assert sum(market_of(s) == m for s in symbols) == c["selected"] >= c["listed"] / 2
        groups = _chain_series({}, u, settings, pd.bdate_range("2026-01-01", periods=4), m)
        assert all(g.eq(0).all() for g in groups.values())


def test_nasdaq_filters_and_normalizes_class_shares():
    directory = """Nasdaq Traded|Symbol|Security Name|ETF|Test Issue
Y|BRK.B|Class B Common Stock|N|N
Y|FOO|Foo Inc|N|N
Y|NONE|Not held|N|N
Y|AAA|ABC|Y|N
Y|TST|Fake|N|Y
Y|FOOW|Foo Warrants|N|N
Y|FOOP|Preferred Stock|N|N
File Creation Time: 1218202618:03||||
"""
    csv = """Fund Holdings as of,"Dec 17, 2026"
Ticker,Sector,Asset Class,Market Value
BRK B,Financials,Equity,"1,000"
FOO,Utilities,Equity,500
USD,Other,Cash,300
"""
    table, dates = america(directory, dict.fromkeys(FUNDS, csv))
    assert set(table.symbol) == {"BRK-B", "FOO", "NONE"}
    cfg = dict(CFG, minimum_listings={"US": 1}, coverage=.5)
    top, meta = choose(table, dates, "US", cfg)
    assert top.symbol.tolist() == ["BRK-B", "FOO"] and meta["listed"] == 3
    with pytest.raises(ValueError, match="可排序"):
        choose(table, dates, "US", dict(cfg, coverage=1))
    with pytest.raises(ValueError, match="日期"):
        choose(table, dict(dates, ITOT=date(2025, 1, 1)), "US", cfg)


def test_company_count_keeps_no_trade_and_ranks_by_cap():
    data = {"上市公司": [{"公司代號": code, "產業別": "91" if code == "9101" else "24", "出表日期": "1151218",
                     "已發行普通股數或TDR原股發行股數": "100"} for code in ["2330", "2317", "9101"]],
            "上市行情": [dict(Date="1151218", Code="2330", ClosingPrice="50")],
            "上櫃公司": [dict(Date="1151219", SecuritiesCompanyCode="1234", SecuritiesIndustryCode="01",
                          IssueShares="20")],
            "上櫃行情": [dict(Date="1151218", SecuritiesCompanyCode="1234", Close="100")]}
    table, dates = taiwan(data)
    assert set(table.symbol) == {"2330.TW", "2317.TW", "1234.TWO"}
    assert table.loc[table.priority.idxmax(), "symbol"] == "2330.TW"
    assert pd.isna(table.set_index("symbol").at["2317.TW", "priority"])
    data["上市行情"][0]["Date"] = "1151217"
    with pytest.raises(ValueError, match="日期"):
        taiwan(data)


def sample(name, dates, value, sector="A"):
    return pd.DataFrame(dict(date=dates, symbol=name, sector=sector, open=value, close=value,
                            high=value+1, low=value-1, volume=10., amount=value*10, net=1.))


def test_snapshot_adjustments_and_real_coverage(tmp_path):
    dates = pd.bdate_range("2024-01-01", periods=201)
    rows = sample("X", dates, np.full(len(dates), 100.)).assign(multiplier=1.)
    rows.loc[0, "volume"] = 0.
    rows.loc[150, "multiplier"] = 2.
    panel = prepare(rows, {"X": "A"})
    assert panel.close.iloc[148:150].tolist() == [100., 200.]
    counts = audit(panel, "US", dict(selected=1, listed=2), end=dates[-1])
    assert counts["usable_coverage"] == .5
    assert audit(panel.iloc[:-1], "US", counts, end=dates[-1])["usable"] == 0
    with pytest.raises(ValueError, match="重複"):
        prepare(pd.concat([rows, rows]), {"X": "A"})
    with pytest.raises(FileNotFoundError, match="snapshot"):
        load_panels(tmp_path, {"chains": {}}, dates[-1])


def test_rotation_timing_missing_flow_and_no_lookahead():
    days = pd.bdate_range("2025-01-02", periods=12, name="date")
    spec = dict(SPEC, min_session_names=2, streak=3, window=2, min_members=1, horizons=[1, 5], top=1)
    one = sample("X", days, np.arange(100., 112.))
    one.loc[3, "net"] = np.nan
    one.loc[5, "open"] = 50.
    stats = sector_panel(one, days, spec)
    assert stats.buy_streak.iloc[3] == 1 and stats.buy_streak.iloc[4:7].isna().all()
    assert stats.buy_streak.iloc[7] == 1
    assert stats.return_1.iloc[4] == pytest.approx(105/50-1)
    assert stats.return_5.iloc[-5:].isna().all()
    panel = pd.concat([one, sample("Y", days, np.arange(112., 100., -1), "B")])
    base = analyze(panel, spec)
    panel.loc[panel.date > days[7], "close"] *= 3.
    after = analyze(panel, spec)
    fields = ["share", "share_lift", "rs", "breadth", "rotation", "with_flows", "rank"]
    pd.testing.assert_frame_equal(base.loc[base.date <= days[7], fields], after.loc[after.date <= days[7], fields])
    assert base.hhi.eq(1.).all()
    assert base.groupby("date").share.sum().round(6).eq(1.).all()
    report = study(base, spec)
    assert report.dates.max() == len(days)-3
    assert not analyze(panel.drop(columns="net"), spec).with_flows.notna().any()


def test_missing_return_cannot_promote_loser():
    rows = pd.DataFrame(dict(date=[1, 1, 2, 2], sector=["A", "B"]*2, rotation=[1., 0.]*2,
                             return_1=[np.nan, .05, .01, -.01], with_flows=np.nan))
    for field in ["share", "share_lift", "breadth", "hhi", "rs", "buy_streak"]:
        rows[field] = rows.rotation
    result = study(rows, dict(SPEC, top=1, horizons=[1]))
    assert result.dates.eq(1).all()
    assert result.top.eq(.01).all()


def test_segment_resets_signals_and_labels_and_blocks_held_position():
    from types import SimpleNamespace
    from quant_trader.backtest.dataset import _prepare_bars
    from quant_trader.backtest.engine import Account, step_day
    from research.broad.snapshot import mark_breaks
    dates = pd.bdate_range("2024-03-04", periods=82, name="date")
    panel = sample("X", dates, np.r_[np.arange(100., 170.), np.arange(10., 22.)])
    breaks = mark_breaks(panel, "TW")
    assert breaks.date.tolist() == [dates[70]]
    stats = sector_panel(panel, dates)
    assert np.isnan(stats.return_5.iloc[67]) and np.isnan(stats.momentum.iloc[-1])
    assert np.isnan(stats.breadth.iloc[70]) and stats.breadth.iloc[71] == 1.
    settings, _ = load_profile("broad")
    bars = _prepare_bars(panel.set_index("date"), dates, settings)
    assert bars.open.iloc[69] == 169. and np.isnan(bars.open.iloc[70]) and np.isnan(bars.atr.iloc[71])
    account = Account(Market.TW, 100., positions={"X": object()})
    with pytest.raises(ValueError, match="斷裂"):
        step_day(account, SimpleNamespace(bars={"X": bars}), dates[70], settings)


def test_latest_provider_manifest_must_be_versioned_and_complete(tmp_path):
    from research.broad.snapshot import SOURCES, ensure_file, latest_sources
    tag, archive = SOURCES["tw_release"].split("/")
    tw = dict(tag_name=tag, assets=[dict(name=archive, digest="sha256:" + SOURCES["tw_sha256"])])
    us = dict(sha=SOURCES["us_revision"], siblings=[
        dict(rfilename=f"data/US/{name}.parquet", lfs={"sha256": h})
        for name, h in SOURCES["us_sha256"].items()])
    assert latest_sources(tw, us) == SOURCES
    with pytest.raises(ValueError):
        latest_sources(tw, dict(us, sha="main"))
    path = tmp_path / "tw.zip"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="快照"):
        ensure_file("unused", path, SOURCES["tw_sha256"])
    assert path.read_bytes() == b"invalid"


def test_broad_rejects_out_of_coverage_backtest_and_paper():
    from quant_trader.cli import main
    for args in [["paper"], ["backtest", "--period", "is"]]:
        with pytest.raises(SystemExit) as exc:
            main(["--profile", "broad", *args])
        assert exc.value.code == 2


def test_offline_report_escapes_dynamic_content_and_omits_forward_labels(tmp_path):
    from research.broad.report import load, render
    for m in ("TW", "US"):
        df = pd.DataFrame(dict(date=["2024-01-02"], sector=["</script>"], rank=1, rank_change=0, members=5,
                               share=.1, share_lift=.2, hhi=.3, breadth=.4, rs=.1, buy_streak=np.nan,
                               flow_coverage=np.nan, return_20=1))
        df.to_csv(tmp_path / f"{m}_rotation.csv", index=False)
    result = load(tmp_path, tmp_path)
    assert "return_20" not in result["TW"][0] and result["US"][0]["buy_streak"] is None
    html = render(result)
    assert html.count("</script>") == 1 and "__DATA__" not in html


def test_scan_uses_traded_units_and_does_not_change_backtest_end(tmp_path):
    from quant_trader.data.broad import scan_settings
    s, _ = load_profile("broad")
    s["data"]["panel_dir"] = str(tmp_path)
    folder = tmp_path / "latest"
    folder.mkdir()
    (folder / "sources.json").write_text("{}")
    days = pd.bdate_range("2024-11-05", periods=20)
    for m, symbol in (("TW", "1234.TW"), ("US", "ABC")):
        series = sample(symbol, days, np.full(len(days), 120.)).assign(unit_factor=1.2, segment=0)
        series.to_parquet(folder / f"{m}.parquet")
    u = dict(minimum_sessions=10, coverage=dict(TW=dict(listed=1), US=dict(listed=1)),
             chains=dict(a=dict(leaders=["ABC"], tw_followers=["1234.TW"])))
    assert load_panels(folder, u, days[-1])["ABC"].close.iloc[-1] == 120.
    assert load_panels(folder, u, days[-1], True)["1234.TW"].close.iloc[-1] == pytest.approx(100.)
    fresh = scan_settings(s, True)
    assert fresh["backtest"]["out_of_sample"][1] == str(days[-1].date())
    assert s["backtest"]["out_of_sample"][1] != fresh["backtest"]["out_of_sample"][1]
    with pytest.raises(ValueError, match="五成"):
        load_panels(folder, dict(u, minimum_sessions=21), days[-1])


def test_treasury_fallback_uses_two_year_and_no_future_data(monkeypatch):
    from types import SimpleNamespace
    from quant_trader.data.broad import treasury_rates

    def fetch(url, **kwargs):
        year = int(url.split('/all?')[0][-4:])
        return SimpleNamespace(raise_for_status=lambda: None,
                               text=f'Date,"1 Yr","2 Yr"\n04/06/{year},5,2.8\n01/01/{year},6,3.9\n')

    monkeypatch.setattr("quant_trader.data.broad.requests.get", fetch)
    rates = treasury_rates(date(2025, 1, 2), date(2025, 4, 4))
    assert rates.DGS2.tolist() == [3.9, 2.8, 3.9]
    assert rates.index.max() == pd.Timestamp("2025-01-01")


def test_roster_and_scan_require_matching_market_close(tmp_path):
    import json
    from research.broad.report import roster, scan_results

    dates = pd.bdate_range("2024-01-04", periods=4)
    frame = sample("ABC", dates, np.full(len(dates), 120.)).assign(
        segment=[0, 1, 1, 2], unit_factor=[1., 1., 1.2, 1.5])
    day = str(dates[2].date())
    stocks = roster(frame, {"ABC": "Tech", "NEW": "Energy"}, day, 2)
    assert stocks.usable.tolist() == [True, False]
    assert stocks.sessions.tolist() == [2, 0]
    assert stocks.price.iloc[0] == pytest.approx(100.) and pd.isna(stocks.price.iloc[1])
    assert scan_results(tmp_path, "US", day, stocks) is None
    meta = {"US": {"day": day, "regime": "NEUTRAL", "count": 1}}
    (tmp_path / "scan_summary.json").write_text(json.dumps(meta))
    rows = pd.DataFrame([dict(ticker="ABC", date=day, regime="NEUTRAL", setup="PULLBACK", score=.55)])
    path = tmp_path / f"scan_us_{day}.csv"
    rows.to_csv(path, index=False)
    assert scan_results(tmp_path, "US", day, stocks)["picks"][0]["ticker"] == "ABC"
    assert scan_results(tmp_path, "US", "2026-10-10", stocks) is None
    rows.assign(ticker="INVALID").to_csv(path, index=False)
    assert scan_results(tmp_path, "US", day, stocks) is None
