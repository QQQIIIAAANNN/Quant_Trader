"""儀表板使用臨時 SQLite、固定的交易時刻和測試權重，不碰使用者資料。"""

import json
import threading
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests

from quant_trader.dashboard import market, server
from quant_trader.dashboard.store import Store, review
from quant_trader.forecast import snapshot

BEFORE = datetime.fromisoformat("2026-12-28T08:59:59+08:00")
OPEN = datetime.fromisoformat("2026-12-28T09:00:00+08:00")


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "forecasts.sqlite")


def example(created="2026-12-28T08:45:00+08:00", rev="v1"):
    rows = {}
    for h in snapshot.DAYS:
        r = dict(days=h, close=105, p10=90, p90=110)
        if h < 20:
            r.update(open=100, high=106, low=99)
        if h in snapshot.TRENDS:
            r.update(up=0.55, beat=0.52)
        rows[h] = r
    return dict(
        schema=1,
        model="external",
        revision=rev,
        symbol="2330.TW",
        close=100,
        as_of="2026-12-24",
        created_at=created,
        waiting=[],
        quotes={},
        targets=list(rows.values()),
    )


def bars():
    future = market.following_days("TW", "2026-12-24")
    return [dict(day="2026-12-24", close=100)] + [
        dict(day=d.date().isoformat(), close=100 + i) for i, d in enumerate(future.index, 1)
    ]


def test_same_key_deduplicated_without_overwrite(store):
    first = store.save(example(), now=BEFORE)
    reopened = Store(store.path)
    assert reopened.save(example(), now=OPEN) == first | {"inserted": False}
    with pytest.raises(ValueError, match="禁止覆寫"):
        store.save(example() | {"close": 120}, now=BEFORE)
    assert reopened.records("2330.TW")[0]["doc"]["close"] == 100
    assert not reopened.records("AAPL")


def test_only_last_eligible_per_revision_counts(store):
    store.save(example(), now=BEFORE)
    store.save(example("2026-12-28T08:50:00+08:00"), now=BEFORE)
    store.save(example("2026-12-28T08:51:00+08:00"), now=OPEN)
    store.save(example(rev="v2"), now=BEFORE)
    records = store.records("2330.TW")
    scores = review(records, bars(), "TW")
    assert len(scores) == 6 and all(s["n"] == 1 for s in scores)
    assert scores[0]["hits"] == scores[0]["covered"] == 1
    assert scores[0]["error"] == pytest.approx(4 / 101)
    assert scores[2]["covered"] == 0
    assert records[0]["excluded"] == "開盤後才入庫"
    assert records[-1]["excluded"] == "已採較晚的盤前版本"
    assert records[1]["outcomes"][-1]["day"] == "2027-01-25"


def test_unsynced_history_does_not_move_the_target(store):
    store.save(example(), now=BEFORE)
    records = store.records("2330.TW")
    daily = bars()
    assert review(records, daily[:1], "TW") == []
    assert review(records, daily[:1] + daily[2:], "TW") == []
    assert len(review(records, daily[:5], "TW")) == 1
    daily[0]["close"] = 50
    assert review(records, daily, "TW") == []
    assert all(r["actual"] is None for r in records[0]["outcomes"])


@pytest.mark.parametrize(
    "bad",
    [
        {"schema": 2},
        {"revision": "<script>"},
        {"symbol": "../test"},
        {"symbol": "ZZZZZZ"},
        {"created_at": "2026-12-24T13:29:00+08:00"},
        {"created_at": "2027-12-28T09:00:01Z"},
        {"created_at": "2026-12-24T18:00:00"},
        {"as_of": "2026-12-25"},
        {"close": float("nan")},
        {"waiting": ["<svg>"]},
        {"quotes": {"NVDA": float("inf")}},
        {"targets": []},
    ],
)
def test_invalid_snapshot(store, bad):
    with pytest.raises(ValueError):
        store.save(example() | bad, now=BEFORE)
    assert not store.saved_symbols()


@pytest.mark.parametrize("bad", [{"days": True}, {"low": 102}, {"p90": 104}, {"up": 1.1}, {"beat": -1}])
def test_invalid_target(store, bad):
    doc = example()
    doc["targets"][0].update(bad)
    with pytest.raises(ValueError):
        store.save(doc, now=BEFORE)


def test_market_ignores_open_session_and_applies_adjustment(monkeypatch):
    timestamps = [int(pd.Timestamp(f"2026-12-{d}T14:30:00Z").timestamp()) for d in [23, 24]]
    quote = dict(open=[80, 101], high=[120, 110], low=[75, 95], close=[100, 102], volume=[20, 21])
    data = dict(
        meta={"symbol": "NVDA"},
        timestamp=timestamps,
        indicators=dict(quote=[quote], adjclose=[{"adjclose": [90, 102]}]),
    )
    fake = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"chart": {"result": [data]}})
    monkeypatch.setattr(market.requests, "get", lambda *a, **kw: fake)
    result = market.history("NVDA", pd.Timestamp("2026-12-24T17:59:59Z"))
    assert len(result) == 1 and result[0]["close"] == 90 and result[0]["open"] == 72
    assert len(market.history("NVDA", pd.Timestamp("2026-12-24T18:00:00Z"))) == 2


def test_cache_survives_network_failure(store, monkeypatch):
    def error(*args):
        raise requests.Timeout

    monkeypatch.setattr(market, "history", lambda *_: bars()[:1])
    good = store.prices("2330.TW", now=BEFORE)
    monkeypatch.setattr(market, "history", error)
    cached = store.prices("2330.TW", refresh=True, now=OPEN)
    assert cached["updated"] == good["updated"] and cached["warning"]
    with pytest.raises(ValueError):
        store.prices("AAPL")


def test_reference_uses_known_bars_not_model(store):
    daily = [
        dict(day=str(d.date()), open=100, low=99, high=101, close=100)
        for d in market.schedule("TW").loc[:"2026-12-24"].tail(300).index
    ]
    targets = market.reference(daily, "TW")
    assert all(x["n"] == 252 and x["p10"] == x["p90"] == 100 for x in targets)
    assert targets[0]["up"] == 0 and targets[-1]["day"] == "2027-01-25"
    assert not store.saved_symbols()


def test_http_local_assets_api_and_limits(store, monkeypatch):
    monkeypatch.setattr(market, "history", lambda *_: bars()[:1])
    with server.server(0, store) as host:
        thread = threading.Thread(target=host.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{host.server_port}"
        try:
            assert "Quant Trader" in requests.get(base).text
            assert requests.get(base + "/app.js").headers["Content-Type"].startswith("text/javascript")
            assert requests.get(base + "/../data/forecast_dashboard.sqlite").status_code == 404
            assert requests.get(base + "/api/view?symbol=bad").status_code == 400
            url = base + "/api/import"
            assert requests.post(url, json=example(), headers={"Origin": "https://other.test"}).status_code == 403
            assert requests.post(url, json=example(), headers={"Host": "other.test"}).status_code == 403
            assert requests.post(url, data=json.dumps(example())).status_code == 400
            assert requests.post(url, json={"x": "x" * 70000}).status_code == 400
            doc = example("2026-12-24T15:00:00+08:00") | {"as_of": "2024-01-05", "created_at": "2024-01-06T00:00:00Z"}
            assert requests.post(url, json=doc).json()["inserted"]
            view = requests.get(base + "/api/view?symbol=2330.TW").json()
            assert len(view["records"]) == 1 and view["reference"] == []
            assert requests.post(base + "/api/run", json=dict(symbol="AAPL", run="../../bad")).status_code == 400
        finally:
            host.shutdown()
            thread.join()


def test_run_uses_existing_predictor_and_tracks_checkpoint(store, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from quant_trader.forecast import predict, train
    from quant_trader.forecast.network import Forecaster

    # 實際載入暫存的 features 測試權重，隔離行情請求、使用固定輸入。
    base = np.zeros((2, len(predict.TARGETS), len(predict.TAUS)))
    model = Forecaster("features", None, base, np.full((2, 6), 0.6), np.zeros(3), np.ones(3), np.zeros(3))
    path = tmp_path / "features" / "live" / "model.pt"
    path.parent.mkdir(parents=True)
    torch.save(model.state_dict(), path)
    monkeypatch.setattr(train, "REPORTS", tmp_path)
    monkeypatch.setattr(snapshot, "model_path", lambda _: path)
    monkeypatch.setattr(server, "options", lambda _: [dict(name="features", missing=[])])
    day = market.last_close("TW", pd.Timestamp.now(tz="UTC"))
    info = dict(symbol="2330.TW", day=pd.Timestamp(day), close=100.0, vol=0.02, waiting=[], quotes={})
    arrays = (np.zeros((128, 6)), np.zeros((128, 5)), np.zeros((1, 3), np.float32), 0)
    monkeypatch.setattr(predict, "inputs", lambda *args: (arrays, info))
    result = server.run_model(store, "2330.TW", "features")
    (saved,) = store.records("2330.TW")
    assert result["inserted"] and saved["source"] == "local"
    assert saved["doc"]["revision"] == snapshot.revision("features")
    assert saved["doc"]["targets"][0]["up"] == pytest.approx(0.6)
    info["symbol"] = "0050.TW"
    assert server.run_model(store, "0050.TW", "features")["inserted"]  # ETF 也能預測


def test_settled_scores_survive_later_price_adjustments(store):
    store.save(example(), now=BEFORE)
    records = store.records("2330.TW")
    first = store.settle("2330.TW", records, bars()[:2])
    assert len(first) == 1 and first[0]["brier"] == pytest.approx(0.45**2)
    changed = [b | {"close": b["close"] / 2} for b in bars()]
    reopened = Store(store.path)
    assert reopened.settle("2330.TW", records, changed) == first
    assert records[0]["outcomes"][0]["actual"] == 101
    assert records[0]["outcomes"][4]["actual"] is None
    assert reopened.settle("2330.TW", records, []) == first
    assert len(reopened.settle("2330.TW", records, bars())) == 3
