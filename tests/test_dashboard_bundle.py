"""離線儀表板只整合同一批次的盤後資料，缺少選用報表仍能閱讀回測。"""
import json

import pandas as pd
import pytest

from quant_trader.backtest.dashboard import write_dashboard

STAMP = "2026-01-07T09:00:00+08:00"


@pytest.fixture
def reports(tmp_path):
    dates = ["2026-01-05", "2026-01-06"]
    for profile, last in [("etf", 102), ("stocks", 103)]:
        prefix = f"{profile}_oos_compare"
        curves = pd.DataFrame({"etf_100": [100, 101], "active": [100, last]}, index=dates)
        stats = []
        for market in ("TW", "US"):
            curves.to_csv(tmp_path / f"{prefix}_{market}_equity.csv", index_label="date")
            for strategy in curves:
                stats.append(dict(market=market, strategy=strategy, start=dates[0], end=dates[1]))
        pd.DataFrame(stats).to_csv(tmp_path / f"{prefix}.csv", index=False)
    return tmp_path


def payload(reports):
    html = write_dashboard(reports).read_text(encoding="utf-8")
    source = html.split('id="dataset">', 1)[1].split("</script>", 1)[0]
    return json.loads(source)


def test_comparison_available_without_optional_pages(reports):
    result = payload(reports)
    assert result["pages"] == {}
    assert "screen" not in result and "long_term" not in result
    assert result["TW"]["curves"]["stocks"] == [100, 103]
    assert result["US"]["curves"]["etf"] == [100, 102]


@pytest.mark.parametrize(
    "stamp,forecast_time,expected",
    [
        (STAMP, STAMP, True),
        (STAMP, None, False),
        (STAMP, "2026-01-07T09:00:01+08:00", False),
        ("", STAMP, False),
        ("", "", False),
    ],
)
def test_screen_requires_matching_forecast_generation(reports, stamp, forecast_time, expected):
    rows = [dict(symbol="2330.TW", market="TW", day="2026-01-06", signals={"candidate": 1})]
    snapshot = json.dumps(dict(generated=stamp, rows=rows))
    (reports / "forecast_screen.json").write_text(snapshot, encoding="utf-8")
    if forecast_time is not None:
        # 其他欄位內有舊時間，不能被誤判為同一次產生的預測。
        entry = dict(market="TW", live={"day": "2026-01-06"}, seen=STAMP, signals={"candidate": 1})
        data = dict(entries={"2330.TW": entry}, generated=forecast_time)
        forecast = "<script>const payload=" + json.dumps(data, separators=(",", ":")) + ";\n</script>"
        (reports / "forecast.html").write_text(forecast, encoding="utf-8")
    result = payload(reports)
    if expected:
        assert result["screen"] == rows
    else:
        assert "screen" not in result
    assert ("forecast" in result["pages"]) == (forecast_time is not None)


@pytest.mark.parametrize(
    "symbol,market,day",
    [
        ("2317.TW", "TW", "2026-01-06"),
        ("2330.TW", "US", "2026-01-06"),
        ("2330.TW", "TW", "2026-01-05"),
    ],
)
def test_matching_timestamp_cannot_mix_symbols_markets_or_dates(reports, symbol, market, day):
    rows = [dict(symbol=symbol, market=market, day=day)]
    snapshot = json.dumps(dict(generated=STAMP, rows=rows))
    (reports / "forecast_screen.json").write_text(snapshot, encoding="utf-8")
    entry = dict(market="TW", live={"day": "2026-01-06"})
    data = json.dumps(dict(entries={"2330.TW": entry}, generated=STAMP))
    (reports / "forecast.html").write_text(f"<script>const payload={data};</script>", encoding="utf-8")
    result = payload(reports)
    assert "screen" not in result and "screenWarning" in result


@pytest.mark.parametrize(
    "override",
    [{"market": None}, {"live": {}}, {"live": None}, {"live": {"day": "2026-01-06", "last": 32}},
     {"quality": {"passed": True}}, {"signals": {"candidate": 1}}],
)
def test_screen_skips_incomplete_or_inconsistent_chart_entries(reports, override):
    rows = [dict(symbol="SPY", market="US", day="2026-01-06")]
    snapshot = json.dumps(dict(generated=STAMP, rows=rows))
    (reports / "forecast_screen.json").write_text(snapshot, encoding="utf-8")
    entry = dict(market="US", live={"day": "2026-01-06"}) | override
    data = json.dumps(dict(entries={"SPY": entry}, generated=STAMP))
    (reports / "forecast.html").write_text(f"<script>const payload={data};</script>", encoding="utf-8")
    result = payload(reports)
    assert "screen" not in result and "screenWarning" in result


def test_embedded_pages_cannot_terminate_parent_json(reports):
    pages = {
        "monitor": '<header>市場觀察</header><script>const event="量價";</script><p>事件</p>',
        "accuracy": '<script>const message="</ScRiPt><img src=x onerror=alert(1)>";</script>',
    }
    for name, html in pages.items():
        (reports / f"{name}.html").write_text(html, encoding="utf-8")
    result = payload(reports)
    assert result["pages"] == pages
    html = (reports / "dashboard.html").read_text(encoding="utf-8")
    assert "<img src=x onerror=alert(1)>" not in html


def test_long_term_results_do_not_require_other_trend_reports(reports):
    folder = reports / "trend"
    folder.mkdir()
    rows = [dict(market="TW", horizon=60, spread=-0.005), dict(market="US", horizon=120, spread=None)]
    pd.DataFrame(rows).to_csv(folder / "long_term.csv", index=False)
    assert payload(reports)["long_term"] == rows


def test_optional_broad_page_prefers_latest_without_changing_core_screen(reports):
    folder = reports / "broad"
    folder.mkdir()
    (folder / "research.html").write_text("<main>fixed</main>")
    assert payload(reports)["pages"]["broad"] == "<main>fixed</main>"
    (folder / "research_latest.html").write_text("<main>latest</main>")
    result = payload(reports)
    assert result["pages"]["broad"] == "<main>latest</main>"
    assert "screen" not in result


def test_prediction_page_excludes_non_model_context_and_checks_screen_digest(reports):
    from research.kronos.chart import render

    live = dict(day="2026-01-06", last=123, trend=True, liquid=True, momentum=.15)
    stock = dict(name="台積電", market="TW", live=live, replay=live, profile="stocks",
                 quality={"passed": True}, flows=[[100, 300, 450, 1]], signals={"candidate": 1})
    render(dict(entries={"2330.TW": stock}, generated=STAMP), reports)
    result = payload(reports)
    assert result["screen"][0]["flows"] == stock["flows"]
    html = result["pages"]["forecast"]
    chart, _ = json.JSONDecoder().raw_decode(html.partition("const payload=")[2])
    item = chart["entries"]["2330.TW"]
    assert set(item) == {"name", "market", "live", "replay"}
    assert item["live"] == item["replay"] == {"day": "2026-01-06", "last": 123}
    assert 'id="diagnosis"' not in html and 'id="context"' not in html
    file = reports / "forecast_screen.json"
    file.write_text(file.read_text().replace('"passed": true', '"passed": false'))
    assert "screen" not in payload(reports)


def test_index_report_is_optional_and_independent_of_the_screen(reports):
    assert "indexed" not in payload(reports)["pages"]
    folder = reports / "indexed"
    folder.mkdir()
    (folder / "index.html").write_text("<main>indexed</main>")
    result = payload(reports)
    assert result["pages"]["indexed"] == "<main>indexed</main>"
    assert "screen" not in result


def test_monthly_research_page_keeps_forecasts_optional(reports):
    folder = reports / "joint_technical"
    folder.mkdir()
    (folder / "index.html").write_text("<main>monthly</main>")
    result = payload(reports)
    assert result["pages"]["monthly"] == "<main>monthly</main>"
    assert "screen" not in result
