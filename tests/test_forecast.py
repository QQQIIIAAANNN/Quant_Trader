import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from helpers import bars, build  # noqa: E402
from quant_trader.forecast import evaluate, generate, network, panel, train  # noqa: E402
from quant_trader.forecast.features import EARLIER, OPENED, OPENING, OVERNIGHT, QUOTES  # noqa: E402


def test_targets_are_future_bars_scaled_by_known_volatility():
    frame, rows, y, end, vol, _ = build(bars())
    i, k = rows[10], 10
    column = panel.TARGETS.index((3, "high"))
    expected = np.log(frame.high.iloc[i + 3] / frame.close.iloc[i]) / (vol[k] * 3**0.5)
    assert y[k, column] == pytest.approx(expected, rel=1e-5)
    assert end[k] == frame.index[i + panel.LAST]


def test_unfinished_targets_are_missing():
    frame, rows, y, end, *_ = build(bars())
    assert rows[-1] == len(frame) - 2 and np.isnat(end[-1])  # 最後一筆只有下一根已知
    due = [d == 1 for d, _ in panel.TARGETS]
    assert np.isfinite(y[-1]).tolist() == due


def test_samples_never_cross_a_price_break():
    raw = bars()
    raw.iloc[200:, :4] *= 5
    frame, rows, y, *_ = build(raw)
    assert frame.segment.iloc[-1] == 1
    assert not len(rows[(rows >= 199) & (rows < 200 + panel.CONTEXT - 1)])
    assert np.nanmax(np.abs(y)) < 20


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
    y[3, panel.CLOSES[-1]] = np.nan
    day = np.array(["2024-01-02"] * 3 + ["2024-01-03"], dtype="datetime64[D]")
    labels = panel.trend_labels(y, np.ones(4), day, np.ones(4, dtype=bool))
    count = len(panel.HORIZONS)
    assert not labels[:3, :count].any()  # 下跌不算上漲
    assert labels[:3, count:].all(axis=1).tolist() == [False, False, True]
    assert labels[3, : count - 1].tolist() == [0, 0] and np.isnan(labels[3, [count - 1, -1]]).all()  # 平盤與還沒到期


def make_store():
    parts = []
    for seed in range(2):
        frame, rows, y, end, vol, x = build(bars(seed))
        day, core = frame.index[rows].to_numpy(), np.arange(len(rows)) % 2 == 0
        fund = np.arange(len(rows)) % 4 == 1
        price = frame.close.to_numpy()[rows] if seed == 0 else np.full(len(rows), np.nan)  # 美股不記實際價格
        parts.append(
            dict(bars=frame[panel.FIELDS].to_numpy(np.float32), stamps=panel.stamps(frame.index),
                 segment=frame.segment.to_numpy(), pos=rows, code=np.zeros(len(rows), int), symbols=np.array(["A"]),
                 columns=x.columns.to_numpy(str), day=day, end=end, core=core, fund=fund, vol=vol, price=price, y=y, x=x.to_numpy(),
                 trend=panel.trend_labels(y, vol, day, core))
        )  # fmt: skip
    return network.Store(parts, "cpu")


@pytest.fixture
def store():
    return make_store()


@pytest.fixture
def rows(store):
    """標籤全部到期的樣本。"""
    return np.flatnonzero(np.isfinite(store.y).all(axis=1))


@pytest.fixture
def stats(store, rows):
    opening = np.isin(store.columns, OPENING)
    return *train.baseline(store, rows, opening), store.x.mean(0), store.x.std(0) + 1e-6, opening


def randomize(model):
    """模型從不修正起點開始；給輸出層隨機權重，輸入才會影響預測。"""
    for part in (model.near, model.later):
        torch.nn.init.normal_(part[-1].weight, std=0.1)


def test_training_rows_expire_before_the_cut(store):
    cut = store.day[len(store.day) // 4]
    wide = store.before(cut, "wide")
    assert len(wide) and store.end[wide].max() <= cut and np.isfinite(store.y[wide]).all()
    assert store.core[store.before(cut)].all() and len(store.before(cut)) < len(wide)


def test_funds_join_the_training_but_are_scored_apart(store):
    first, last = store.day[[0, -1]]
    stocks, funds, both = (set(store.before(last, pool)) for pool in ("core", "funds", "main"))
    assert stocks and funds and stocks.isdisjoint(funds) and both == stocks | funds
    assert store.fund[store.between(first, last, "funds")].all() and not store.fund[store.between(first, last)].any()


def test_check_rows_start_inside_the_period(store):
    first, last = store.day[[50, 100]]
    chosen = store.between(first, last)
    assert store.core[chosen].all() and store.day[chosen].min() >= first and store.day[chosen].max() <= last
    assert np.isin(np.flatnonzero(store.core[50:101]) + 50, chosen).all()


def test_store_window_ends_at_prediction_day(store, rows):
    row = rows[-1]
    (window, _, x, market), y, _, mask = store.batch(np.array([row]))
    np.testing.assert_array_equal(x[0, 0], store.x[row])
    np.testing.assert_array_equal(y[0, 0], store.y[row])
    assert mask.all()
    last = panel.clean(bars(1))
    i = last.index.get_loc(pd.Timestamp(store.day[row]))
    assert window.shape == (1, panel.CONTEXT, 6) and market.item() == 1
    assert window[0, -1, 3].item() == pytest.approx(last.close.iloc[i], rel=1e-5)


def test_long_window_scores_each_bar_with_its_own_target(store, rows):
    span = 8
    anchor = store.anchors(rows, span)[-1:]
    allowed = store.allow(rows[rows <= anchor[0] - 2])
    (window, _, x, _), y, _, mask = store.batch(anchor, span, allowed)
    assert window.shape[1] == panel.CONTEXT + span - 1
    np.testing.assert_array_equal(y[0], store.y[anchor[0] - span + 1 : anchor[0] + 1])
    np.testing.assert_array_equal(x[0], store.x[anchor[0] - span + 1 : anchor[0] + 1])
    assert mask[0].tolist() == [True] * (span - 2) + [False] * 2


def test_recent_samples_are_drawn_more_often():
    day = np.array(["2014-01-01", "2020-01-01"], dtype="datetime64[D]")
    early, late = train.recency(day, "2020-01-01", half_life=6)
    assert late / early == pytest.approx(2, rel=1e-3) and early + late == pytest.approx(1)


def test_normalization_ignores_bars_after_context():
    window = torch.rand(2, panel.CONTEXT + 4, 6)
    changed = window.clone()
    changed[:, panel.CONTEXT :] *= 3
    first, second = network.normalize(window), network.normalize(changed)
    torch.testing.assert_close(first[:, : panel.CONTEXT], second[:, : panel.CONTEXT])


def test_untrained_model_shifts_the_baseline_by_the_expected_gap(store, rows, stats):
    base, prior, *_ = stats
    quantiles, up = network.Forecaster("features", None, *stats).predict(store, rows)
    gap = store.x[rows][:, np.isin(store.columns, OPENING)].sum(axis=1)
    days = np.array([d for d, _ in panel.TARGETS])
    np.testing.assert_allclose(quantiles, base[store.market[rows]] + (gap[:, None] / days**0.5)[..., None], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(up, prior[store.market[rows]], rtol=1e-4)


def test_losses_start_from_the_historical_volatility_baseline(store, rows):
    base, prior = train.baseline(store, rows)
    quantiles, up = train.historical(store, rows).predict(store, rows)
    np.testing.assert_allclose(quantiles, base[store.market[rows]], rtol=1e-5)
    np.testing.assert_allclose(up, prior[store.market[rows]], rtol=1e-5)


def test_next_day_and_later_days_are_learned_apart(store, rows, stats):
    model = network.Forecaster("features", None, *stats)
    before = model.predict(store, rows)
    torch.nn.init.normal_(model.near[-1].weight, std=0.1)
    quantiles, chance = (np.isclose(a, b).all(axis=0) for a, b in zip(before, model.predict(store, rows)))
    np.testing.assert_array_equal(quantiles.all(axis=1), [d > 1 for d, _ in panel.TARGETS])
    np.testing.assert_array_equal(chance[: len(panel.HORIZONS)], [h > 1 for h in panel.HORIZONS])  # 假資料沒有同業可比強弱


def test_earlier_runs_see_no_quotes_and_less_of_the_other_markets(store):
    x = store.x.copy()
    x[:, [list(store.columns).index(name) for name in EARLIER]] = np.arange(1, len(EARLIER) + 1)  # 認得出讀的是哪一欄
    table = pd.DataFrame(x, columns=store.columns)
    unchanged = table.columns.difference([*OVERNIGHT, *QUOTES])
    for before, moved in dict(quotes=table[OVERNIGHT], opens=[[1, 2, 3]], closes=[[4, 5, 6]]).items():
        seen = pd.DataFrame(store.earlier(torch.tensor(x), before).numpy(), columns=store.columns)
        assert not seen[QUOTES].to_numpy().any() and seen[unchanged].equals(table[unchanged])
        np.testing.assert_array_equal(seen[OVERNIGHT], np.broadcast_to(moved, (len(x), 3)))


def test_training_mixes_different_execution_times(store):
    known = list(store.columns).index("quote_known")
    x = store.on_device["x"][store.x[:, known] > 0][:, None]
    mixed = store.at_various_times(x, dict(quotes=0.3, opens=0.2))
    kept = mixed[:, 0, known] > 0
    assert 0.35 < kept.float().mean() < 0.65
    assert mixed[kept].equal(x[kept]) and store.at_various_times(x, {}).equal(x)


def test_rewinding_changes_every_prediction_input(store, rows, stats):
    model = network.Forecaster("features", None, *stats)
    randomize(model)
    before, expected = model.predict(store, rows)[0], store.earlier(store.on_device["x"], "quotes")
    store.rewind("quotes")
    assert store.batch(rows)[0][2][:, 0].equal(expected[rows]) and not np.allclose(before, model.predict(store, rows)[0])
    np.testing.assert_array_equal(store.x, expected)


def test_second_stage_starts_from_the_features_model(store, rows, stats):
    first = network.Forecaster("features", None, *stats)
    randomize(first)
    expected = first.predict(store, rows)
    second = network.Forecaster("features", None, *stats, start=first).train()
    assert not second.start.training and not any(p.requires_grad for p in second.start.parameters())
    for a, b in zip(expected, second.predict(store, rows)):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)


@pytest.fixture
def small(store, tmp_path, monkeypatch):
    """用假資料訓練一次的 features 版；檢查期含還沒到期的標籤。"""
    cut, last = store.day[np.isfinite(store.y).all(axis=1)].max(), store.day.max()
    monkeypatch.setattr(train, "REPORTS", tmp_path)
    monkeypatch.setitem(train.CFG["periods"], "small", dict(train=cut, check=[cut, last]))
    monkeypatch.setitem(train.CFG["runs"], "features", train.settings("features") | dict(steps=5, epochs=2, batch=64))
    train.fit("features", "small", store)
    return tmp_path / "features" / "small"


def test_training_records_comparable_losses(small):
    history = json.loads((small / "history.json").read_text())
    assert [h["epoch"] for h in history] == [0, 1, 2]
    assert history[-1]["train"] < history[0]["train"] and all(np.isfinite(h["check"]) for h in history)


def test_finished_run_is_not_trained_again(small, store):
    before = torch.load(small / "model.pt")
    train.fit("features", "small", store)
    for name, value in torch.load(small / "model.pt").items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_weights_of_an_older_network_are_refused(small):
    state = torch.load(small / "model.pt")
    torch.save({name.replace("near", "body"): value for name, value in state.items()}, small / "model.pt")
    with pytest.raises(ValueError, match="重跑"):
        train.restore("features", "small")


def test_changed_settings_need_a_new_folder(small, store, monkeypatch):
    monkeypatch.setitem(train.CFG["runs"]["features"], "seed", 7)
    with pytest.raises(ValueError):
        train.fit("features", "small", store)


def test_evaluation_ignores_unfinished_targets(small, store, monkeypatch):
    monkeypatch.setattr(evaluate, "REPORTS", train.REPORTS)
    table, gaps = evaluate.evaluate("small", ["features", "features"], store, 1, "check")
    row = table.loc[("TW", "features")]
    assert np.isfinite([row["下一根_損失"], row["命中1"]]).all() and 0.5 <= row["一律猜同邊1"] <= 1


def test_dropped_inputs_have_no_effect(store, monkeypatch):
    cut = store.day[np.isfinite(store.y).all(axis=1)].max()
    monkeypatch.setitem(train.CFG["periods"], "small", dict(train=cut))
    monkeypatch.setitem(train.CFG["runs"], "features", train.settings("features") | dict(drop=["vol5", "gap"]))
    model = train.create("features", "small", store).eval()
    randomize(model)
    window, stamp, x, market = store.batch(np.arange(4))[0]
    for name, same in dict(vol5=True, gap=True, vol20=False).items():
        changed = x.clone()
        changed[..., list(store.columns).index(name)] += 1
        assert torch.equal(model(window, stamp, x, market)[0], model(window, stamp, changed, market)[0]) == same


@pytest.mark.parametrize("run, unseen, seen", [("features", OPENED, QUOTES), ("opened", QUOTES, OPENED)])
def test_only_the_opened_version_sees_the_opening_price(store, monkeypatch, run, unseen, seen):
    monkeypatch.setitem(train.CFG["periods"], "small", dict(train=store.day[np.isfinite(store.y).all(axis=1)].max()))
    model = train.create(run, "small", store).eval()
    randomize(model)
    window, stamp, x, market = store.batch(np.arange(4))[0]
    for names, same in ((unseen, True), (seen, False)):
        changed = x.clone()
        changed[..., np.isin(store.columns, names)] += 1
        assert torch.equal(model(window, stamp, x, market)[0], model(window, stamp, changed, market)[0]) == same


def test_opened_version_starts_from_the_opening_price(store, monkeypatch):
    monkeypatch.setitem(train.CFG["periods"], "small", dict(train=store.day[np.isfinite(store.y).all(axis=1)].max()))
    known = np.flatnonzero(store.x[:, list(store.columns).index("open_known")])
    quantiles, _ = train.create("opened", "small", store).predict(store, known)
    np.testing.assert_allclose(quantiles[:, 0], store.y[known, 0, None].repeat(len(network.TAUS), 1), atol=1e-4)


def test_noise_is_added_only_while_training(store, rows, stats):
    model = network.Forecaster("features", None, *stats, noise=0.5)
    randomize(model)
    inputs = store.batch(rows[:4])[0]
    first, second = (model.train()(*inputs)[0] for _ in range(2))
    assert not torch.equal(first, second)
    first, second = (model.eval()(*inputs)[0] for _ in range(2))
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_interval_block_shrinks_when_dates_are_thinned():
    values = np.random.default_rng(0).normal(0.5, 1, 30)
    low, high = evaluate.interval(values, step=20)
    assert low < values.mean() < high
    assert np.isnan(evaluate.interval(values, step=1)).all()  # 不到兩個區塊，無法估計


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
