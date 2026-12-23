from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quant_trader.forecast import panel

torch = pytest.importorskip("torch")

from quant_trader.forecast import evaluate, generate, network, predict, train  # noqa: E402

N = 600


def bars(seed=0, n=N):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    open_ = close * np.exp(rng.normal(0, 0.005, n))
    index = pd.bdate_range("2010-01-01", periods=n, name="date")
    high, low = np.maximum(open_, close) * 1.01, np.minimum(open_, close) * 0.99
    return pd.DataFrame(dict(open=open_, high=high, low=low, close=close, volume=rng.uniform(1e5, 1e6, n)), index=index)


def market(index, seed=9):
    """假的大盤狀態，欄位與 market_state 相同。"""
    names = ["index_vol20", "days_to_next", "index_mom1", "index_mom5", "index_mom20", "lead0", "lead1"]
    values = np.random.default_rng(seed).normal(0, 1, (len(index), len(names)))
    return pd.DataFrame(values, index=index, columns=names)


def build(raw):
    frame = panel.clean(raw)
    x = panel.features(frame, market(raw.index))
    rows, y, end, vol = panel.samples(frame, x)
    return frame, rows, y, end, vol, x.to_numpy(np.float32)[rows]


def test_inputs_do_not_see_the_future():
    raw = bars()
    _, rows, *_, x = build(raw)
    changed = raw.copy()
    changed.iloc[400:] *= 1.3
    _, again, *_, x2 = build(changed)
    known = rows[rows < 400 - panel.LAST]
    assert len(known) > 50 and np.array_equal(known, again[: len(known)])
    np.testing.assert_array_equal(x[: len(known)], x2[: len(known)])


def test_lead_move_covers_only_sessions_finished_before_the_next_open():
    lead = pd.Series([100.0, 110, 121, 133.1], index=pd.to_datetime(["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"]))
    friday, monday = pd.DatetimeIndex(["2024-01-05"]), pd.DatetimeIndex(["2024-01-08"])
    # 台股週五收盤後到週一開盤前，走完的是美股週五那天
    assert panel.lead_move(friday, monday, lead, 1)[0] == pytest.approx(np.log(110 / 100))
    # 美股週五收盤後到週一開盤前，走完的是台股週一那天
    assert panel.lead_move(friday, monday, lead, 0)[0] == pytest.approx(np.log(121 / 110))


def test_targets_are_future_bars_scaled_by_known_volatility():
    frame, rows, y, end, vol, _ = build(bars())
    i, k = rows[10], 10
    column = panel.TARGETS.index((3, "high"))
    expected = np.log(frame.high.iloc[i + 3] / frame.close.iloc[i]) / (vol[k] * 3**0.5)
    assert y[k, column] == pytest.approx(expected, rel=1e-5)
    assert end[k] == frame.index[i + panel.LAST]


def test_samples_never_cross_a_price_break():
    raw = bars()
    raw.iloc[200:, :4] *= 5
    frame, rows, *_ = build(raw)
    assert frame.segment.iloc[-1] == 1
    assert not len(rows[(rows > 200 - panel.LAST) & (rows < 200 + panel.CONTEXT - 1)])


def test_liquidity_rank_uses_only_past_trading_value():
    index = pd.bdate_range("2010-01-01", periods=50)
    values = {s: pd.Series(np.arange(50.0) + i, index=index) for i, s in enumerate("ABC")}
    before = panel.liquidity_rank(values, index)
    values["A"] = values["A"].where(index < index[30], 1e9)
    after = panel.liquidity_rank(values, index)
    pd.testing.assert_frame_equal(before.iloc[:30], after.iloc[:30])
    assert after["A"].iloc[-1] == 1


def test_trend_labels_compare_with_same_day_median():
    y = np.zeros((4, len(panel.TARGETS)))
    y[:3, panel.CLOSES] = np.array([-3, -2, -1])[:, None]
    day = np.array(["2024-01-02"] * 3 + ["2024-01-03"], dtype="datetime64[D]")
    labels = panel.trend_labels(y, np.ones(4), day, np.ones(4, dtype=bool))
    count = len(panel.HORIZONS)
    assert not labels[:, :count].any()  # 下跌與平盤都不算上漲
    assert labels[:, count:].all(axis=1).tolist() == [False, False, True, False]


def make_store():
    parts = []
    for seed in range(2):
        frame, rows, y, end, vol, x = build(bars(seed))
        day, core = frame.index[rows].to_numpy(), np.arange(len(rows)) % 2 == 0
        parts.append(
            dict(bars=frame[panel.FIELDS].to_numpy(np.float32), stamps=panel.stamps(frame.index),
                 segment=frame.segment.to_numpy(), pos=rows, code=np.zeros(len(rows), int), symbols=np.array(["A"]),
                 day=day, end=end, core=core, vol=vol, y=y, x=x, trend=panel.trend_labels(y, vol, day, core))
        )  # fmt: skip
    return network.Store(parts, "cpu")


def test_split_requires_labels_to_expire_inside(monkeypatch):
    store = make_store()
    last = store.day[len(store.day) // 4]
    monkeypatch.setitem(network.CFG["split"], "train", [store.day.min(), last])
    wide = store.split("train", "wide")
    assert len(wide) and store.end[wide].max() <= last < store.day.max()
    assert store.core[store.split("train")].all() and len(store.split("train")) < len(wide)


def test_store_window_ends_at_prediction_day():
    store = make_store()
    row = len(store.pos) - 1
    (window, _, x, market), y, _, mask = store.batch(np.array([row]))
    np.testing.assert_array_equal(x[0, 0], store.x[row])
    np.testing.assert_array_equal(y[0, 0], store.y[row])
    assert mask.all()
    last = panel.clean(bars(1))
    i = last.index.get_loc(pd.Timestamp(store.day[row]))
    assert window.shape == (1, panel.CONTEXT, 6) and market.item() == 1
    assert window[0, -1, 3].item() == pytest.approx(last.close.iloc[i], rel=1e-5)


def test_long_window_scores_each_bar_with_its_own_target():
    store, span = make_store(), 8
    rows = np.arange(len(store.pos))
    anchor = store.anchors(rows, span)[-1:]
    allowed = store.allow(rows[: anchor[0] - 1])
    (window, _, x, _), y, _, mask = store.batch(anchor, span, allowed)
    assert window.shape[1] == panel.CONTEXT + span - 1
    np.testing.assert_array_equal(y[0], store.y[anchor[0] - span + 1 : anchor[0] + 1])
    np.testing.assert_array_equal(x[0], store.x[anchor[0] - span + 1 : anchor[0] + 1])
    assert mask[0].tolist() == [True] * (span - 2) + [False] * 2


def test_normalization_ignores_bars_after_context():
    window = torch.rand(2, panel.CONTEXT + 4, 6)
    changed = window.clone()
    changed[:, panel.CONTEXT :] *= 3
    first, second = network.normalize(window), network.normalize(changed)
    torch.testing.assert_close(first[:, : panel.CONTEXT], second[:, : panel.CONTEXT])


def test_untrained_model_equals_baseline():
    store = make_store()
    rows = np.arange(len(store.pos))
    base, prior = train.baseline(store, rows)
    model = network.Forecaster("features", None, base, prior, store.x.mean(0), store.x.std(0))
    quantiles, up = model.predict(store, rows)
    np.testing.assert_allclose(quantiles, base[store.market], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(up, prior[store.market], rtol=1e-4)


def test_second_stage_starts_from_the_features_model():
    store = make_store()
    rows = np.arange(len(store.pos))
    stats = (*train.baseline(store, rows), store.x.mean(0), store.x.std(0))
    first = network.Forecaster("features", None, *stats)
    torch.nn.init.normal_(first.head.weight, std=0.1)
    expected = first.predict(store, rows)
    second = network.Forecaster("features", None, *stats, start=first).train()
    assert not second.start.training and not any(p.requires_grad for p in second.start.parameters())
    for a, b in zip(expected, second.predict(store, rows)):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)


def test_restored_model_predicts_the_same(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "REPORTS", tmp_path)
    store = make_store()
    rows = np.arange(len(store.pos))
    model = train.create("features", store)
    torch.nn.init.normal_(model.head.weight, std=0.1)
    (tmp_path / "features").mkdir()
    torch.save(model.state_dict(), tmp_path / "features" / "best.pt")
    for a, b in zip(model.predict(store, rows), train.restore("features").predict(store, rows)):
        np.testing.assert_array_equal(a, b)


def test_live_inputs_equal_the_training_sample():
    settings = network.CFG["markets"]["US"]
    full = {name: bars(seed) for seed, name in enumerate(["AAPL", settings["calendar"], *settings["leads"]])}
    today = 400
    # 起點當天只知道本市場到今天、另一市場到下次開盤前的收盤
    known = {name: frame.iloc[: today + 1 + (name in settings["leads"])] for name, frame in full.items()}
    (window, stamp, x, market), info = predict.inputs("AAPL", known.get)

    frame = panel.clean(full["AAPL"])
    features = panel.features(frame, panel.market_state("US", full.get))
    rows, *_ = panel.samples(frame, features)
    assert today in rows and info["day"] == frame.index[today] and predict.MARKETS[market] == "US"
    np.testing.assert_allclose(x[0], features.iloc[today], rtol=1e-5)
    np.testing.assert_array_equal(window, frame[panel.FIELDS].iloc[today + 1 - panel.CONTEXT : today + 1].to_numpy(np.float32))
    np.testing.assert_array_equal(stamp, panel.stamps(frame.index[today + 1 - panel.CONTEXT : today + 1]))


def yahoo(monkeypatch, start, end, daily, hourly):
    """假的 Yahoo；報價是 end 時的收盤 10，當日高低為 11 與 9。"""
    quote = dict(regularMarketTime=end, regularMarketDayHigh=11.0, regularMarketDayLow=9.0, regularMarketPrice=10.0)
    quote |= dict(regularMarketVolume=500, currentTradingPeriod=dict(regular=dict(start=start, end=end)))
    ticker = SimpleNamespace(history=lambda interval="1d", **_: daily if interval == "1d" else hourly, history_metadata=quote)
    monkeypatch.setattr(predict.yf, "Ticker", lambda _: ticker)


def quotes(index, value=8.0):
    return pd.DataFrame(value, index=index, columns=["Open", "High", "Low", "Close", "Adj Close", "Volume"])


def test_unfinished_session_is_not_used(monkeypatch):
    now = pd.Timestamp.now(tz="America/New_York")
    start = now - pd.Timedelta(hours=1)
    days = pd.DatetimeIndex([start.normalize() - pd.Timedelta(days=1), start.normalize()])
    yahoo(monkeypatch, start, now + pd.Timedelta(hours=1), quotes(days), quotes(days))
    assert predict.recent("AAPL").index.tolist() == [days[0].tz_localize(None)]


def test_missing_days_are_filled_from_hours_and_the_closing_quote(monkeypatch):
    start, end = (pd.Timestamp(f"2024-01-05 {t}", tz="America/New_York") for t in ("09:30", "16:00"))
    daily = quotes(pd.date_range(end=start.normalize(), periods=4))
    daily["Adj Close"] = 4.0  # 之後配過息，還原價是原價的一半
    daily.iloc[[1, 3]] = np.nan
    hourly = quotes(pd.date_range(start - pd.Timedelta(days=3), end, freq="1h"), 9.5)
    yahoo(monkeypatch, start, end, daily, hourly)
    frame = predict.recent("AAPL")
    assert frame.index.tolist() == pd.date_range("2024-01-02", periods=4).tolist()
    assert frame.close.tolist() == [4.0, 4.75, 4.0, 5.0]
    assert frame.iloc[-1].tolist() == [4.75, 5.5, 4.5, 5.0, 500.0]


def test_interval_block_shrinks_when_dates_are_thinned():
    values = np.random.default_rng(0).normal(0.5, 1, 30)
    low, high = evaluate.interval(values, step=20)
    assert low < values.mean() < high


def test_pinball_and_auc():
    tau = torch.tensor(network.TAUS)
    loss = network.pinball(torch.zeros(1, len(tau)), torch.tensor([2.0]))
    torch.testing.assert_close(loss[0], tau * 2)
    assert evaluate.auc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([False, False, True, True])) == 1


@pytest.fixture
def tiny():
    """隨機權重的小型 Kronos；需要已下載的上游原始碼。"""
    if not network.SOURCE.exists():
        pytest.skip("尚未下載 Kronos 原始碼")
    torch.manual_seed(0)
    return network.upstream().Kronos(4, 4, 2, 32, 4, 64, 0.0, 0.0, 0.0, 0.0, True)


def test_cached_inference_matches_the_upstream_training_forward(tiny):
    length = 12
    first, second = torch.randint(0, 16, (2, 3, length + 1))
    stamp = torch.randint(0, 5, (3, length, 5))
    expected = tiny.train()(first[:, :-1], second[:, :-1], stamp, use_teacher_forcing=True, s1_targets=first[:, 1:])
    memory, steps = generate.Memory(tiny, length), []
    for part in (slice(0, 7), *(slice(i, i + 1) for i in range(7, length))):  # 先讀歷史，再逐根生成
        hidden = memory.read(first[:, part], second[:, part], stamp[:, part])
        following = first[:, part.start + 1 : part.stop + 1]
        steps.append((tiny.head(hidden), memory.second_logits(hidden, following)))
    for a, b in zip(expected, zip(*steps)):
        torch.testing.assert_close(a, torch.cat(b, 1), atol=1e-4, rtol=1e-4)


def test_repeated_memory_keeps_each_window_apart(tiny):
    first, second = torch.randint(0, 16, (2, 2, 6))
    stamp = torch.randint(0, 5, (2, 6, 5))
    memory = generate.Memory(tiny.eval(), 6)
    memory.read(first[:, :5], second[:, :5], stamp[:, :5])
    memory.repeat(3)
    last = memory.read(*(t[:, 5:].repeat_interleave(3, 0) for t in (first, second, stamp)))
    whole = generate.Memory(tiny, 6).read(first, second, stamp)[:, -1:]
    torch.testing.assert_close(last, whole.repeat_interleave(3, 0), atol=1e-4, rtol=1e-4)
