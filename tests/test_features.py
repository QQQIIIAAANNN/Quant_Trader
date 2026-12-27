import numpy as np
import pandas as pd
import pytest

from helpers import bars, build, quoted, reported, sheet, state
from quant_trader.config import FORECAST as CFG
from quant_trader.data.disposition import NOTHING
from quant_trader.forecast import features as f


def dates(*days):
    return pd.DatetimeIndex(days)


def overnight(*inputs, late=()):
    return f.overnight_features(*inputs, "US", late)


def expected(moves, realized, news=1.0):
    return f.ridge(f.reaction(moves, realized, news), moves)[0]


def test_inputs_do_not_see_the_future():
    raw = bars()
    _, rows, *_, x = build(raw)
    changed = raw.copy()
    changed.iloc[400:] *= 1.3
    _, again, *_, x2 = build(changed, quoted(raw))
    known = rows[rows < 400]
    assert len(known) > 200 and np.array_equal(known, again[: len(known)])
    np.testing.assert_array_equal(x[: len(known)], x2[: len(known)])


def test_session_move_covers_only_sessions_finished_before_the_next_open():
    close = pd.Series([100.0, 110, 121, 133.1], index=dates("2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"))
    friday, monday = dates("2024-01-05"), dates("2024-01-08")
    # 台股週五收盤後到週一開盤前，走完的是美股週五那天
    assert f.session_move(friday, monday, close, 1)[0] == pytest.approx(np.log(110 / 100))
    # 美股週五收盤後到週一開盤前，走完的是台股週一那天
    assert f.session_move(friday, monday, close, 0)[0] == pytest.approx(np.log(121 / 110))
    assert np.isnan(f.session_move(friday, monday, close.iloc[:2], 0)[0])  # 台股週一休市或還沒收盤


def test_opening_move_uses_the_open_and_ignores_the_rest_of_that_day():
    source = pd.DataFrame(dict(open=[99.0, 105.0], close=[100.0, 500.0]), index=dates("2024-01-05", "2024-01-08"))
    friday, monday = dates("2024-01-05"), dates("2024-01-08")
    assert f.opening_move(friday, monday, source)[0] == pytest.approx(np.log(105 / 100))
    assert np.isnan(f.opening_move(friday, monday, source.iloc[:1])[0])  # 當天休市或還沒開盤
    tuesday = dates("2024-01-09")
    assert f.opening_move(friday, tuesday, source)[0] == pytest.approx(np.log(500 / 100))  # 週二還沒開盤，先算到週一收盤


def test_reaction_learns_from_realized_outcomes_only():
    rng = np.random.default_rng(0)
    moves = rng.normal(0, 1, (500, 2))
    realized = 0.5 * moves[:, 0] + rng.normal(0, 0.1, 500)
    guess = expected(moves, realized)
    assert np.corrcoef(guess[300:], realized[300:])[0, 1] > 0.9
    changed = realized.copy()
    changed[400:] = 5
    np.testing.assert_array_equal(guess[:401], expected(moves, changed)[:401])


def test_a_closed_market_is_inferred_from_the_others():
    rng = np.random.default_rng(0)
    first = rng.normal(0, 1, 500)
    moves = np.column_stack([first, first + rng.normal(0, 0.3, 500)])
    realized = 0.5 * first
    past = f.reaction(moves, realized, 1)
    closed = np.where([True, False], np.nan, moves)  # 第一個市場休市，走勢相近的第二個有開

    def miss(moves):
        return np.abs(f.ridge(past, moves)[0] - realized)[300:].mean()

    assert miss(closed) < 0.6 * miss(np.nan_to_num(closed))  # 比當作沒有漲跌準
    whole, seen = (f.ridge(past, table)[1][300:] for table in (moves, closed))
    assert (seen < whole).all()  # 看得到的變少，預期的變異也變小


def test_predicting_the_evening_before_equals_the_simulated_training_input():
    raw, sources, rng = bars(), CFG["markets"]["US"], np.random.default_rng(1)
    frame, unit, opens = f.clean(raw), pd.Series(0.02, index=raw.index), sources["opens"]
    both = [*sources["closes"], *opens]
    known = state(raw.index).assign(quote=np.nan, **{name: rng.normal(0, 0.1, len(raw)) for name in both})
    whole = overnight(frame, known, sheet(), unit)
    assert not whole[f.LEFT].any()  # 開盤前最後一刻，沒有還不知道的走勢
    for stage, late in zip(f.STAGES, (opens, both)):
        now = known.copy()
        now.loc[now.index[-1], late] = np.nan
        live, sample = overnight(frame, now, sheet(), unit, late=late).iloc[-1], whole.iloc[-1]
        np.testing.assert_allclose(live[f.OVERNIGHT], sample[[f"{name}_before_{stage}" for name in f.OVERNIGHT]])
        assert live[f.LEFT] > 0
        halfway = overnight(frame, known, sheet(), unit, late=late).iloc[-1]  # 已經有當下的漲跌，但還沒走完
        assert halfway[f.LEFT] == live[f.LEFT] and halfway.expected_gap == sample.expected_gap != live.expected_gap


def test_company_news_hardly_changes_the_expected_reaction():
    rng = np.random.default_rng(0)
    moves = rng.normal(0, 1, (500, 2))
    calm = 0.5 * moves[:, 0] + rng.normal(0, 0.1, 500)
    jumpy = calm + np.where(np.arange(500) % 60 == 0, 8 * np.sign(moves[:, 1]), 0)  # 每 60 天一次和隔夜走勢無關的大漲大跌
    pulled = [np.abs(expected(moves, jumpy, news) - expected(moves, calm, news))[100:].mean() for news in (np.inf, 1)]
    assert pulled[1] < pulled[0] / 3


def test_limit_lock_is_flagged_for_taiwan_only():
    raw = bars()
    raw.iloc[-1, :4] = raw.close.iloc[-2] * 1.07  # 2012 年的漲停，一價到底
    frame = f.clean(raw)
    unit = pd.Series(0.02, index=frame.index)
    locked = f.limit_features(frame, "TW", unit).limit_locked
    assert locked.iloc[-1] == 1 and not locked.iloc[:-1].any()
    assert not f.limit_features(frame, "US", unit).to_numpy().any()


def report_inputs(frame, reports, market="US"):
    return f.report_features(reports, frame, pd.Series(0.02, index=frame.index), market, frame.index[-1] + pd.offsets.BDay())


def test_report_moves_the_first_session_after_it_is_public():
    days = pd.bdate_range("2024-01-22", periods=10)
    before, after = "2024-01-25T12:00:00Z", "2024-01-25T21:30:00Z"  # 紐約 07:00 與 16:30
    for market, time, day, early in [("US", before, "2024-01-25", False), ("US", after, "2024-01-26", True), ("TW", "2024-01-25T01:00:00Z", "2024-01-26", True)]:
        event = f.reactions(reported(time), days, market).iloc[0]
        assert days[event["at"]] == pd.Timestamp(day) and event.early == early


def test_scheduled_reports_are_known_ahead_in_america_only():
    frame = f.clean(bars())
    reports = reported(*(f"{frame.index[i]:%Y-%m-%d}T14:00:00Z" for i in (150, 215, 280)))
    out = report_inputs(frame, reports)
    assert out.report_next.to_numpy().nonzero()[0].tolist() == [149, 214, 279]
    assert out.report_week.to_numpy().nonzero()[0].tolist()[:4] == [145, 146, 147, 148]
    assert out.report_today.to_numpy().nonzero()[0].tolist() == [150, 215, 280]
    moves = np.abs(np.log(frame.close).diff()).iloc[[150, 215]] / 0.02
    assert out.report_next_size.iloc[279] == pytest.approx(np.log(moves.mean().clip(0.3, 15)))
    taiwan = report_inputs(frame, reports, "TW")
    assert taiwan.report_next.to_numpy().nonzero()[0].tolist() == [150, 215, 280]  # 公布當天結束後才知道
    assert not taiwan.filter(regex="week|month").to_numpy().any()


def test_surprise_is_seen_only_after_the_report():
    frame, i = f.clean(bars()), 200
    day = f"{frame.index[i]:%Y-%m-%d}"
    seen = np.log1p(20 / 10)
    after = report_inputs(frame, reported(f"{day}T22:00:00Z"))
    assert after.surprise_next.iloc[i] == seen and not after.surprise_next.drop(frame.index[i]).any()
    assert not after.surprise_last.iloc[: i + 1].any() and after.surprise_last.iloc[i + 1] == seen
    assert after.surprise_last.iloc[i + 1 + f.FADE] == pytest.approx(seen / 2)
    before = report_inputs(frame, reported(f"{day}T12:00:00Z"))  # 開盤前才公布：前一晚只知道會公布，不知道好壞
    assert before.report_next.iloc[i - 1] == 1 and not before.surprise_next.any() and not before.surprise_last.iloc[:i].any()


def test_next_report_is_guessed_from_the_same_quarter_last_year():
    frame = f.clean(bars())
    out = report_inputs(frame, reported(*(f"{frame.index[i]:%Y-%m-%d}T14:00:00Z" for i in (150, 215, 280))))
    guess = frame.index[150] + pd.Timedelta(days=364)
    ahead = pd.Series((guess - frame.index).days, index=frame.index)
    chosen = out.report_month[out.report_month.eq(1) & (frame.index < guess)]
    assert ahead[chosen.index].between(8, 28).all() and len(chosen) == 15  # 三週


def test_report_after_a_holiday_still_counts_as_the_next_session():
    raw = bars()
    known = state(raw.index)
    known.iloc[-1, known.columns.get_loc("days_to_next")] = 6  # 連假：下一個交易日在六天後
    following = raw.index[-1] + pd.Timedelta(days=6)
    x = f.features(f.clean(raw), known, "US", reported(f"{following:%Y-%m-%d}T12:00:00Z"), quoted(raw), NOTHING)
    assert x.report_next.iloc[-1] == 1


def test_quotes_replace_the_expected_gap_only_when_known():
    raw = bars()
    frame, own = f.clean(raw), quoted(raw).assign(after=np.nan, open=np.nan)
    unit = pd.Series(0.02, index=frame.index)
    out = overnight(frame, state(raw.index), own, unit)
    assert not out[f.QUOTES].iloc[:300].to_numpy().any()  # 還沒有任何報價
    assert out.quote_known.iloc[300:].all() and not out.quote_own.iloc[300:399].any() and out.quote_own.iloc[399:-1].all()
    np.testing.assert_allclose(out[f.OPENING].sum(axis=1).iloc[399:420], own.move.iloc[400:421] / 0.02)  # 紀錄還不夠時直接採用
    blind = overnight(frame, state(raw.index).assign(quote=np.nan), own.iloc[:0], unit)
    pd.testing.assert_series_equal(out.expected_gap, blind.expected_gap)
    assert not blind[f.QUOTES].to_numpy().any()


def test_opening_price_is_known_only_after_the_open():
    raw = bars()
    frame, own, unit = f.clean(raw), quoted(raw), pd.Series(0.02, index=raw.index)
    out = overnight(frame, state(raw.index), own, unit)
    assert out.open_known.iloc[:-1].all() and not out[f.OPENED].iloc[-1].any()  # 最後一天之後還沒開盤
    np.testing.assert_allclose((out.expected_gap + out.open_gap).iloc[:-1], own.open.iloc[1:] / 0.02)
    waiting = overnight(frame, state(raw.index).assign(open=np.nan), own, unit)
    assert not waiting[f.OPENED].to_numpy().any()  # 大盤還沒有開盤價
    pd.testing.assert_frame_equal(waiting.drop(columns=f.OPENED), out.drop(columns=f.OPENED))


def test_own_quotes_are_corrected_by_their_past_errors():
    raw = bars()
    frame, unit = f.clean(raw), pd.Series(0.02, index=raw.index)
    gap = np.log(raw.open / raw.close.shift())
    noise = pd.Series(np.random.default_rng(1).normal(0, 0.01, len(raw)), raw.index)
    opened = (gap / 0.02).shift(-1).iloc[300:-1]

    def guess(move):
        return overnight(frame, state(raw.index), sheet(move=move).iloc[100:], unit)[f.OPENING].sum(axis=1).iloc[300:-1]

    np.testing.assert_allclose(guess(gap), opened, atol=1e-9)  # 一向準確的報價不修正
    raw_error = ((gap + noise) / 0.02).shift(-1).iloc[300:-1] - opened
    assert (guess(gap + noise) - opened).std() < 0.9 * raw_error.std()


def test_old_quotes_are_trusted_less():
    raw, rng = bars(), np.random.default_rng(7)
    frame, unit, gap = f.clean(raw), pd.Series(0.02, index=raw.index), np.log(raw.open / raw.close.shift())
    old = pd.Series(rng.random(len(raw)) < 0.5, raw.index)
    move = gap + rng.normal(0, 0.001, len(raw)) + old * rng.normal(0, 0.05, len(raw))  # 很久沒成交的報價幾乎沒有參考價值
    opened = (gap / 0.02).shift(-1).iloc[300:-1]

    def miss(age):
        out = overnight(frame, state(raw.index), sheet(move=move, age=age), unit).iloc[300:-1]
        return (out[f.OPENING].sum(axis=1) - opened).std(), out.quote_own

    known, own = miss(old * 300.0)
    assert known < 0.8 * miss(0.0)[0]
    assert set(own.round(3)) == {1.0, round(f.STALE / (f.STALE + 300), 3)}


def test_other_stocks_sharpen_the_gap_without_own_quotes():
    raw = bars()
    frame, unit = f.clean(raw), pd.Series(0.02, index=raw.index)
    opened = (np.log(raw.open / raw.close.shift()) / 0.02).shift(-1).iloc[300:-1]

    def miss(quotes):
        return (overnight(frame, state(raw.index), quotes, unit)[f.OPENING].sum(axis=1).iloc[300:-1] - opened).std()

    known = quoted(raw, first=100).assign(move=np.nan, after=np.nan, open=np.nan)
    assert miss(known) < 0.8 * miss(known.iloc[:0])


def test_after_hours_trades_sharpen_the_expected_gap():
    raw = bars()
    frame, unit = f.clean(raw), pd.Series(0.02, index=raw.index)
    opened = (np.log(raw.open / raw.close.shift()) / 0.02).shift(-1).iloc[300:-1]

    def miss(quotes):
        return (overnight(frame, state(raw.index), quotes, unit).expected_gap.iloc[300:-1] - opened).std()

    known = quoted(raw, first=100).assign(move=np.nan)
    assert miss(known) < 0.8 * miss(known.iloc[:0])


def test_lead_compares_futures_with_the_basis_of_the_past_week():
    ret = pd.Series(0.01, pd.bdate_range("2024-01-01", periods=8))
    settle = ret + [0, 0, 0, 0, 0, 0.02, -0.02, 0]  # 第六天收盤後多走 2%，隔天現股補上
    np.testing.assert_allclose(f.around_close(sheet(settle=settle), ret).lead, [np.nan, np.nan, 0, 0, 0, 0.02, -0.004, -0.004], atol=1e-12)


def test_futures_quotes_start_from_their_settlement_after_the_close():
    raw = bars()
    frame, unit = f.clean(raw), pd.Series(0.02, index=raw.index)
    gap, ret = np.log(raw.open / raw.close.shift()), np.log(raw.close).diff()
    lead = pd.Series(np.random.default_rng(3).normal(0, 0.01, len(raw)), raw.index)
    known = sheet(move=gap - lead.shift(), settle=ret + lead.diff())

    def miss(quotes):
        guess = overnight(frame, state(raw.index), quotes, unit)[f.OPENING].sum(axis=1)
        return (guess - gap.shift(-1) / 0.02).iloc[300:-1].std()

    assert miss(known) < 0.7 * miss(known.assign(settle=np.nan))


def test_closing_auction_noise_is_expected_to_reverse():
    raw = bars()
    noise = pd.Series(np.random.default_rng(3).normal(0, 0.03, len(raw)), raw.index)
    raw["close"] *= np.exp(noise)
    raw["high"], raw["low"] = raw[["high", "close"]].max(axis=1), raw[["low", "close"]].min(axis=1)
    frame, unit, gap = f.clean(raw), pd.Series(0.02, index=raw.index), np.log(raw.open / raw.close.shift())

    def miss(quotes):
        return (overnight(frame, state(raw.index), quotes, unit).expected_gap - gap.shift(-1) / 0.02).iloc[300:-1].std()

    known = sheet(before=-noise)
    assert miss(known) < 0.8 * miss(known.assign(before=np.nan))


def test_markets_share_the_same_columns():
    raw = bars()
    frame, known = f.clean(raw), state(raw.index)
    taiwan = f.features(frame, known, "TW", reported(), quoted(raw), NOTHING)
    america = f.features(frame, known, "US", reported("2010-10-20T21:00:00Z"), quoted(raw).iloc[:0], NOTHING)
    assert taiwan.columns.equals(america.columns) and taiwan.iloc[-1].notna().all() and america.iloc[-1].notna().all()
