"""前瞻虛擬盤。刻意錯開決策、報價和觀察時間，不需外部服務。"""
import json
from datetime import date, datetime
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from threading import Thread

import pytest

from quant_trader.backtest import practice, server
from quant_trader.execution import briefing

NOW = int(datetime.fromisoformat("2026-12-21T15:00:00+00:00").timestamp())


def brief():
    return dict(day="2026-12-18", trade_day="2026-12-21", month_end=False, created=NOW-80,
                sessions=[[NOW-1800, NOW+21600]], market="US", ranking="月動能", llm=None, errors=[],
                picks=["NVDA"], rows=[dict(ticker="NVDA", flags=[], reference=100)])


def quote(t, price, stamp):
    return dict(price=price, ticker=t, time=stamp, fetched=stamp+1, source="yahoo", failed=False)


def tick(state, price, now, plan=None, stamp=None, extra=None):
    journal = []
    prices = {"SPY": quote("SPY", 610, now-1), "NVDA": quote("NVDA", price, stamp or now-1)}
    prices["NVDA"].update(extra or {})
    practice.advance(state, brief() if plan is None else plan, prices, now,
                     lambda k, v: journal.append((k, v)))
    return journal


def started():
    return dict(practice.initial("US"), mode="run", authorized=NOW-60)


def test_paper_uses_fresh_later_quotes_fees_and_no_repeat():
    s = started()
    assert [k for k, _ in tick(s, 100, NOW)] == ["決策", "BUY"]
    lot = s["positions"]["NVDA"]
    assert lot["shares"] == 37 and lot["stop"] == 92
    assert s["cash"] == pytest.approx(30000-3700*1.0005)
    assert not tick(s, 100, NOW+2)
    assert tick(s, 90, NOW+30)[0][0] == "觸價"
    assert not tick(s, 90, NOW+35, stamp=NOW+29)
    assert tick(s, 82, NOW+60, plan={})[0][0] == "SELL"
    assert not s["positions"] and not s["orders"]
    assert s["realized"] == pytest.approx(37*(82*.9995-100*1.0005))
    assert s["cash"] == pytest.approx(s["initial"]+s["realized"])
    assert not tick(s, 100, NOW+90)
    assert s["benchmark"] < 30000 and s["worst"] < 0


@pytest.mark.parametrize("age,extra", [(120, {}), (60, {}), (1, {"failed": True}), (-1, {}), (1, {"ticker":"FAKE"})])
def test_never_fill_from_old_unrelated_or_future_quote(age, extra):
    s = started()
    tick(s, 100, NOW, stamp=NOW-age, extra=extra)
    assert not s["positions"]
    updated = dict(brief(), picks=[], created=NOW+4)
    tick(s, 100, NOW+5, plan=updated)
    assert not s["positions"] and not s["orders"]


def test_monthly_only_risk_and_irreversible_loss_lock():
    s = started()
    tick(s, 100, NOW)
    tick(s, 103, NOW+10, dict(brief(), trade_day="2027-01-04", picks=[]))
    assert "NVDA" in s["positions"]
    s["mode"] = "risk"
    tick(s, 89, NOW+40, dict(brief(), errors=["LLM 複核失敗"]))
    assert tick(s, 84, NOW+90)[0][0] == "SELL"
    s["cash"] = 21000
    practice.mark(s)
    assert s["locked"]
    s["cash"] = 30000
    practice.mark(s)
    assert s["locked"]


def test_failed_model_or_changed_strategy_cannot_create_exposure():
    for b in (dict(brief(), errors=["LLM 複核失敗"]), dict(brief(), llm="other"),
              dict(brief(), created=NOW+1)):
        s = dict(started(), strategy=["月動能", None])
        tick(s, 100, NOW, plan=b)
        assert not s["positions"] and s["month"] is None
    s = started()
    tick(s, 100, NOW+21600)
    assert not s["orders"] and not s["positions"]


def test_persistence_pause_beats_inflight_tick(tmp_path, monkeypatch):
    clock = [NOW-40]
    monkeypatch.setattr(practice.time, "time", lambda: clock[0])
    (tmp_path / "brief_US.json").write_text(json.dumps(brief()))
    def get(t):
        return quote(t, 100, NOW-1)
    account = practice.Practice(tmp_path, SimpleNamespace(get=get))
    account.control("US", "run")
    clock[0] = NOW
    account.tick("US")
    second = practice.Practice(tmp_path)
    previous = second.read("US")
    assert previous["state"]["positions"] and previous["journal"][0]["kind"] == "BUY"
    assert not second.read("TW")["state"]["positions"]
    second.control("US", "pause")
    assert not account.save(previous["state"], previous["revision"], [], NOW)
    assert account.read("US")["state"]["mode"] == "pause"


def test_local_controls_only(tmp_path):
    http = server.ThreadingHTTPServer(("127.0.0.1", 0), server.handler(tmp_path / "dashboard.sqlite"))
    thread = Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        origin = f"http://127.0.0.1:{http.server_port}"
        url = origin+"/api/practice"
        for value, status in [("https://other.invalid", 403), (origin, 200)]:
            req = Request(url, data=b'{"market":"TW","mode":"risk"}', headers={
                "Content-Type": "application/json", "X-Quant-Practice": "1", "Origin": value})
            try:
                with urlopen(req) as res:
                    assert res.status == status
            except HTTPError as exc:
                assert exc.code == status
        with urlopen(url+"?market=TW") as res:
            assert json.load(res)["state"]["mode"] == "risk"
    finally:
        http.shutdown()
        thread.join()
        http.server_close()


def test_fundamental_and_event_timing():
    info = dict(mostRecentQuarter=NOW-86400*50, debtToEquity=55, trailingPE=15, revenueGrowth=.2, profitMargins=.1)
    values, flags = briefing.financial(info, date(2026,12,21))
    assert not flags and values["debt"] == .55
    info.pop("trailingPE")
    assert briefing.financial(info, date(2026,12,21))[1] == ["本益比缺值"]
    cfg, _ = briefing.settings()
    event = dict(title="2330 台積電停工", published="2026-12-21T09:00:00+00:00",
                 seen="2026-12-21T14:45:00+00:00", source="上市重訊", url="https://example.com",
                 status="公告", topics=["AI 供應鏈"])
    assert not briefing.recent([event], NOW-3600, cfg)
    assert not briefing.recent([event], NOW+72*3600, cfg)
    result = briefing.recent([event, dict(event, status="待核實")], NOW, cfg)
    assert len(result) == 1 and result[0]["risk"]
    assert briefing.matches("NVDA", "輝達晶片出口")


def test_reviewer_must_return_exact_set_and_cannot_add_orders():
    r = briefing.Review(ticker="NVDA", decision="allow", reason="符合條件")
    def client(rows):
        parsed = SimpleNamespace(stop_reason="end_turn", parsed_output=briefing.Reviews(rows=rows))
        return SimpleNamespace(messages=SimpleNamespace(parse=lambda **kw: parsed))
    rows = [dict(ticker="NVDA")]
    assert briefing.review(rows, [], "fake", client([r]))["NVDA"] == r
    for invalid in [[], [r, r], [r.model_copy(update={"ticker":"TSLA"})],
                    [r.model_copy(update={"decision":"skip"})]]:
        with pytest.raises(ValueError):
            briefing.review(rows, [], "fake", client(invalid))


def test_keep_sector_cap_and_fail_closed_missing_joint(monkeypatch):
    plan = dict(day="2026-12-18")
    def rows():
        return [dict(ticker=f"TEST{i}", flags=[], sector="tech", six=.1, year=.3, seen=NOW-864000)
                for i in range(6)]
    monkeypatch.setattr(briefing.time, "time", lambda: NOW)
    sources = {"Fed": "0 則入選"}
    assert len(briefing.prepare("US", plan, rows(), [], sources)["picks"]) == 3
    monkeypatch.setattr(briefing, "joint_ranks", lambda *_: {}["missing"])
    assert not briefing.prepare("US", plan, rows(), [], sources, joint=True)["picks"]
    monkeypatch.setattr(briefing, "review", lambda *_: {}["missing"])
    assert not briefing.prepare("US", plan, rows(), [], sources, model="mock")["picks"]


def test_scheduled_refresh_uses_local_open_and_skips_holidays(tmp_path, monkeypatch):
    monkeypatch.setattr(briefing, "ROOT", tmp_path)
    start = int(datetime.fromisoformat("2026-12-21T14:30:00+00:00").timestamp())
    assert not briefing.due("US", start-2701)
    assert briefing.due("US", start-2700)
    assert not briefing.due("US", start+86400*4)
    (tmp_path / "brief_US.json").write_text(json.dumps(brief()))
    assert not briefing.due("US", NOW)
    assert briefing.due("US", start+86400)


def test_publish_no_implicit_model_and_read_in_server(tmp_path, monkeypatch):
    monkeypatch.setattr(briefing, "ROOT", tmp_path)
    monkeypatch.setattr(briefing.time, "time", lambda: NOW)
    monkeypatch.setattr(briefing, "news", lambda: ([], {"Fed":"0 則入選"}, {}))
    monkeypatch.setattr(briefing, "snapshot", lambda *_: [
        dict(ticker="NVDA", six=.15, year=.35, reference=100, flags=[], seen=NOW-1)])
    assert briefing.publish(["US"], False, None)
    data = practice.Practice(tmp_path).read("US")
    assert data["ready"] and data["brief"]["picks"] == ["NVDA"] and data["brief"]["llm"] is None


def test_taiwan_holiday_and_gap():
    stamp = int(datetime.fromisoformat("2026-12-21T01:02:00+00:00").timestamp())
    account = dict(practice.initial("TW"), mode="run", authorized=stamp-60)
    plan = dict(brief(), created=stamp-120, market="TW", sessions=[[stamp-120, stamp+3600]],
                picks=["2330.TW"], rows=[dict(ticker="2330.TW", flags=[], reference=100)])
    prices = {"2330.TW": quote("2330.TW", 110, stamp-1), "0050.TW": quote("0050.TW", 100, stamp-1)}
    practice.advance(account, plan, prices, stamp, lambda *_: None)
    assert not account["positions"]
    prices["2330.TW"] = quote("2330.TW", 102, stamp+30)
    practice.advance(account, plan, prices, stamp+31, lambda *_: None)
    assert account["positions"]["2330.TW"]["shares"] > 0
    assert practice.fee("TW", 1000, sell=True) == 24


def test_technical_only_distinguishes_prior_and_rejects_mixed_versions(tmp_path, monkeypatch):
    import pandas as pd

    symbols = briefing.UNIVERSE["US"]["symbols"]
    file = tmp_path / "US_2026-12-18.csv"
    monkeypatch.setattr(briefing, "resolve_path", lambda _: tmp_path)
    rows = pd.DataFrame(dict(symbol=symbols, day="2026-12-18", score=1.5, percentile=.85, model="abc",
                             stock_up20=.57, index_up20=.6, prior_only="5 20"))
    rows.loc[1, "prior_only"] = ""
    rows.to_csv(file, index=False)
    result = briefing.joint_ranks("US", "2026-12-18")
    assert result[symbols[0]]["prior_only"] and not result[symbols[1]]["prior_only"]
    assert result[symbols[0]]["score"] != result[symbols[0]]["stock_up20"]
    rows.loc[0, "model"] = "changed"
    rows.to_csv(file, index=False)
    with pytest.raises(ValueError):
        briefing.joint_ranks("US", "2026-12-18")
