import numpy as np
import pandas as pd
import pytest

from research.kronos.forecast import COLUMNS
from research.kronos import accuracy, ledger, validation


def history():
    rows = []
    for i in range(6):
        day = pd.Timestamp("2025-11-01") + pd.offsets.MonthBegin(i)
        rows.append(dict(symbol="SPY", market="US", horizon=5, as_of=day, target=day+pd.Timedelta(days=7),
                         last=100., p10=95., p90=105., median=104., up=24, samples=32, actual=115., sigma=.1))
    return pd.DataFrame(rows)


def test_calibration_never_uses_holdout_or_straddling_returns():
    data = history()
    extra = data.iloc[[0]].copy()
    extra["as_of"], extra["target"] = pd.Timestamp("2026-03-30"), pd.Timestamp("2026-04-07")
    both = pd.concat([data, extra], ignore_index=True)
    test, fits = accuracy.calibrate(both)
    assert len(test) == 1 and fits.fit_dates.item() == 5
    assert test.adjusted_high.item() == pytest.approx(115.)
    both.loc[both.target > accuracy.CUT, "actual"] = 240.
    changed, other = accuracy.calibrate(both)
    pd.testing.assert_frame_equal(fits, other)
    assert changed.adjusted_high.item() == test.adjusted_high.item()
    assert changed.hv_low.item() == test.hv_low.item()


def test_one_market_date_is_not_many_independent_observations():
    data = history().iloc[[0, -1]]
    copies = pd.concat([data.assign(symbol=f"stock{i}") for i in range(20)])
    test, fits = accuracy.calibrate(copies)
    assert fits.fit_dates.item() == 1 and fits.fit_n.item() == 20
    assert test.adjusted_high.isna().all()
    assert "adjusted_score" not in accuracy.evaluate(test)


def test_greater_coverage_alone_does_not_ensure_a_better_score():
    sample = history().head(1)
    sample["actual"] = 106.
    narrow = accuracy.interval(sample.actual, sample["last"], sample.p10, sample.p90)
    wide = accuracy.interval(sample.actual, sample["last"], sample.p10-20, sample.p90+20)
    assert wide["coverage"] > narrow["coverage"]
    assert narrow["score"] < wide["score"]
    assert narrow["score"] == pytest.approx(.2)


def test_flat_tolerance_and_brier_score():
    sample = history().head(1)
    sample["actual"] = 100.00001
    scores = accuracy.evaluate(sample)
    assert scores["hits"] == scores["rising"] == scores["strong_up"] == 0
    assert scores["brier"] == pytest.approx(.75**2)
    sample["median"] = 100.
    assert accuracy.evaluate(sample)["hits"] == 1


def save(root, name, generated, target="2026-12-28", median=110.):
    folder = root / "published" / "2026-12-18"
    folder.mkdir(exist_ok=True, parents=True)
    frame = pd.DataFrame([dict(symbol="SPY", generated=generated, as_of="2026-12-18", horizon=5, target=target,
                               last=100., median=median, p10=90., p90=120., up=24, samples=32)])
    frame.to_csv(folder / f"{name}.csv", index=False)


def test_ledger_keeps_correction_before_open_and_excludes_late_redos(tmp_path):
    pytest.importorskip("exchange_calendars")
    save(tmp_path, "first", "2026-12-18T22:00Z", target="2026-12-29")
    save(tmp_path, "revised", "2026-12-19T10:00Z")
    save(tmp_path, "repeat", "2026-12-20T10:00Z", median=109.)
    save(tmp_path, "late", "2026-12-21T14:30Z", target="2026-12-30")
    table = ledger.settle(tmp_path, pd.Timestamp("2026-12-28T21:01Z"))
    assert table.status.tolist() == ["pending"]
    assert table["median"].item() == 110 and table.versions.item() == 4
    assert table.target.item() == pd.Timestamp("2026-12-28")
    assert table.actual.isna().all()


def test_missing_close_pending_and_after_open_do_not_count(tmp_path):
    pytest.importorskip("exchange_calendars")
    save(tmp_path, "late", "2026-12-21T14:30Z")
    now = pd.Timestamp("2026-12-30T22:00Z")
    assert ledger.settle(tmp_path, now).status.tolist() == ["excluded"]
    save(tmp_path, "first", "2026-12-19T22:00Z")
    assert ledger.settle(tmp_path, now).status.tolist() == ["missing"]
    root = tmp_path / "2026-12-29"
    root.mkdir()
    bars = pd.DataFrame(50., index=pd.to_datetime(["2026-12-18", "2026-12-29"]), columns=COLUMNS)
    bars.to_parquet(root / "SPY.parquet")
    assert ledger.settle(tmp_path, now).status.tolist() == ["missing"]
    bars.loc[pd.Timestamp("2026-12-28")] = 55.
    bars.sort_index().to_parquet(root / "SPY.parquet")
    settled = ledger.settle(tmp_path, now)
    assert settled.status.tolist() == ["settled"]
    assert settled.actual.item() == pytest.approx(110.)  # 兩端同快照，處理 1 拆 2
    page = accuracy.refresh(tmp_path / "reports", tmp_path, now)
    assert "__DATA__" not in page.read_text(encoding="utf-8")
    assert pd.read_csv(page.parent / "validation/scores.csv").hits.tolist() == [1]


def test_fixed_windows_no_overlap_and_invalid_long_path_does_not_hide_short(monkeypatch):
    from types import SimpleNamespace

    days = pd.bdate_range("2025-09-10", periods=151)
    for n in (5, 20, 60):
        ranges = [(d, future[n-1]) for d, future, ns in validation.windows(days) if n in ns]
        assert all(b[0] >= a[1] for a, b in zip(ranges, ranges[1:]))
    bars = pd.DataFrame({"close": np.arange(len(days))+1}, index=days)
    monkeypatch.setattr(validation, "load_bars", lambda _: bars)
    monkeypatch.setattr(validation, "calendar", lambda _: SimpleNamespace(sessions_in_range=lambda *_: days[80:]))

    def simulate(symbol, history, dates, *, audit):
        assert history.index[-1] < dates[0] and audit
        output = np.ones((32, len(dates), 4))
        if len(dates) == 60:
            output[3, 50, 3] = -1
        return output
    monkeypatch.setattr(validation, "paths", simulate)
    rows = validation.reconstruct("SPY")
    assert rows[rows.horizon == 60].valid.tolist() == [False]
    assert rows[rows.horizon != 60].valid.all()


def test_no_forward_fill_on_closed_target_and_no_naive_timestamps(tmp_path):
    pytest.importorskip("exchange_calendars")
    now = pd.Timestamp("2026-12-29T22:00Z")
    save(tmp_path, "holiday", "2026-12-18T21:01Z", target="2026-12-25")
    assert ledger.settle(tmp_path, now).status.item() == "missing"
    save(tmp_path, "unknown", "2026-12-19T18:00")
    with pytest.raises(ValueError, match="時區"):
        ledger.settle(tmp_path, now)


def test_calibration_report_separates_missing_and_completed_samples(tmp_path):
    output = tmp_path / "reports"
    folder = output / "validation"
    folder.mkdir(parents=True)
    history().assign(valid=True).to_csv(folder / "history.csv", index=False)
    accuracy.refresh(output, tmp_path, pd.Timestamp("2026-12-19T12:00Z"))
    result = pd.read_csv(folder / "scores.csv")
    assert result.source.tolist() == ["holdout"]
    assert result.n.item() == 1 and result.adjusted_coverage.item() == 1


def test_forward_pairs_only_settled_probabilities_on_same_rows():
    data = history()
    assert "paired_n" not in accuracy.evaluate(data)
    data["index_up"] = [.65, .4, np.nan, 1.3, .33, .33]
    data["stock_up"] = [.6, .51, .7, .7, np.nan, np.nan]
    result = accuracy.evaluate(data)
    assert result["paired_n"] == 2
    assert result["index_up_hit"] == .5 and result["stock_up_hit"] == 1
    assert result["index_up_brier"] == pytest.approx((.35**2 + .6**2) / 2)


def test_shared_model_settlements_do_not_mix_with_original_probabilities():
    data = history()
    data["joint_up"] = [.7, .3, np.nan, np.nan, np.nan, np.nan]
    result = accuracy.evaluate(data)
    assert result["joint_n"] == 2 and result["joint_hit"] == .5
    assert result["joint_brier"] == pytest.approx(.29)
    assert "paired_n" not in result
