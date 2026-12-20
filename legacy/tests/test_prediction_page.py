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
