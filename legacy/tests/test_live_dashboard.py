"""交易資料庫使用原引擎結果，歷史查詢不能看到之後的交易。"""
import json
import sqlite3
from contextlib import closing
from threading import Thread
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from quant_trader.backtest import ledger, server
from quant_trader.backtest.engine import simulate
from quant_trader.config import load_profile, market_of, tradable_tickers
from quant_trader.models import Market


@pytest.fixture
def database(tmp_path, synthetic_raw, monkeypatch):
    path = tmp_path / "dashboard.sqlite"
    monkeypatch.setattr(ledger, "load_raw", lambda *_: synthetic_raw)
    settings, _ = load_profile("etf")
    settings["backtest"]["out_of_sample"] = ["2020-01-01", "2022-01-01"]
    monkeypatch.setattr(ledger, "parameters", lambda _: (settings, load_profile("etf")[1]))
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(ledger.SCHEMA)
        ledger.write_profile(db, "etf", {}, "batch-1")
    return path


def read(path, route="account", run="etf_TW", **params):
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        return server.query(db, "/api/" + route, dict(run=run, **params))


def test_expanded_pool_does_not_change_paper_profile():
    settings, universe = ledger.parameters("etf_plus")
    original, base = load_profile("etf")
    assert settings["risk"] == original["risk"]
    assert settings["technical"] == original["technical"]
    assert settings["costs"] == original["costs"]
    assert set(tradable_tickers(base)) == {"0050.TW", "QQQ", "SPY"}
    symbols = tradable_tickers(universe)
    assert {m: sum(market_of(t) == m for t in symbols) for m in Market} == {Market.TW: 12, Market.US: 16}


@pytest.mark.parametrize("market", list(Market))
def test_matches_engine_and_reconciles_cash(database, synthetic_data, market):
    data, settings = synthetic_data
    series = data[market]
    initial = settings["capital"][market.value.lower()]["initial"]
    expected = simulate(series, settings, series.calendar[0], series.calendar[-1], initial)
    result = read(database, run="etf_" + market.value)
    assert len(result["fills"]) == len(expected.fills) > 0
    assert [r["equity"] for r in result["curve"]] == pytest.approx(expected.equity.tolist())
    assert all(f["signal"] < f["day"] for f in result["fills"])
    pnl = sum(f["pnl"] or 0 for f in result["fills"])
    assert pnl == pytest.approx(sum(t.pnl for t in expected.trades))
    assert initial + pnl + sum(h["pnl"] for h in result["balance"]["holdings"]) == pytest.approx(
        result["balance"]["equity"])


def test_cutoff_excludes_future_fills_and_candles(database):
    first = read(database)["fills"][-1]
    day = first["signal"]
    result = read(database, day=day)
    assert not result["fills"]
    assert result["balance"]["orders"][0]["ticker"] == first["ticker"]
    assert result["curve"][-1]["day"] == day
    bars = read(database, "chart", ticker=first["ticker"], day=day)["bars"]
    assert bars[-1][0] == day
    assert read(database, "chart", ticker="' OR 1=1 --")["bars"] == []
    with pytest.raises(ValueError):
        read(database, day="1999-01-01")


def test_rebuild_failure_preserves_old_database(database, monkeypatch):
    monkeypatch.setattr(ledger, "company_names", lambda: {})
    def fail(*args):
        raise ValueError("行情缺漏")
    monkeypatch.setattr(ledger, "write_profile", fail)
    with pytest.raises(ValueError):
        ledger.rebuild(database)
    assert read(database)["updated"] == "batch-1"


def test_server_observes_db_updates_and_only_serves_whitelisted_routes(database):
    http = server.ThreadingHTTPServer(("127.0.0.1", 0), server.handler(database))
    thread = Thread(target=http.serve_forever, daemon=True)
    thread.start()
    def get(path):
        with urlopen(f"http://127.0.0.1:{http.server_port}/" + path, timeout=5) as response:
            return json.load(response)
    try:
        assert get("api/runs")[0]["updated"] == "batch-1"
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("UPDATE runs SET updated='batch-2'")
        assert get("api/account?run=etf_TW")["updated"] == "batch-2"
        for path, code in [("dashboard.sqlite", 404), ("../.env", 404), ("api/account?run=none", 400)]:
            with pytest.raises(HTTPError) as error:
                get(path)
            assert error.value.code == code
    finally:
        http.shutdown()
        thread.join()
        http.server_close()


def test_quote_tickers_use_existing_universe_only(database):
    us = read(database, "instruments", market="US")
    assert {r["ticker"] for r in us} == {"SPY", "QQQ"}
    assert read(database, "quote", ticker="0050.TW") == "0050.TW"
    with pytest.raises(ValueError):
        read(database, "quote", ticker="other")


def test_swing_history_is_isolated_and_filtered(tmp_path):
    path = tmp_path / "swing.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE results(market,pool,sample,method,stop);
            INSERT INTO results VALUES ('US','stocks','in_sample','ma','close'),
                ('TW','stocks','in_sample','ma','close'), ('US','stocks','in_sample','ma','none');
            CREATE TABLE trades AS SELECT * FROM results;
        """)
    params = dict(market="US", pool="stocks", sample="in_sample", method="ma", stop="close")
    result = server.swing_query(path, params)
    assert len(result["results"]) == 2 and result["trades"] == [params]
    with pytest.raises(ValueError):
        server.swing_query(path, dict(params, pool="' OR 1=1 --"))
