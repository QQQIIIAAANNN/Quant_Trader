import numpy as np
import pandas as pd
import pytest
import requests

from quant_trader.data import disposition as d
from quant_trader.forecast.features import disposition_features


def row(code, announced, span, text, reason="連續三次"):
    """證交所的一列；櫃買中心的迄日在前一欄。"""
    return ["1", announced, code, "名稱", "1", reason, span, "第一次處置", text]


BATCH = "３處置措施：\nａ以人工管制之撮合終端機執行撮合作業（約每{}分鐘撮合一次）。"


@pytest.mark.parametrize("text, expected", [("5", 5), ("２０", 20), ("二", 2), ("十", 10), ("二十五", 25), ("四十五", 45), ("二百七十", 270)])
def test_intervals_are_read_in_any_notation(text, expected):
    assert d.number(text) == expected


def test_only_batch_matching_of_stocks_is_kept():
    listed = dict(stat="OK", data=[
        row("2330", "115/12/18", "115/12/21～115/12/30", BATCH.format("二")),
        row("1325", "98/08/27", "98/08/28～98/09/03", " "),  # 只預收款券
        row("030852", "115/11/24", "115/11/25～115/12/01", BATCH.format("二")),  # 權證
    ])  # fmt: skip
    over = [["1", "115/12/23", "3259 ", "鑫創", "2", "115/12/24~115/12/31", "連續3個營業日", "再次處置", "(約每 25 分鐘撮合一次)"], ["2", "115/12/24", "", "", "", "", "", "", "本日無處置資料"]]
    assert d.parse(listed).to_numpy().tolist() == [["2330", *map(pd.Timestamp, ("2026-12-18", "2026-12-21", "2026-12-30")), 2]]
    assert d.parse(dict(tables=[dict(data=over)])).iloc[0].tolist() == ["3259", *map(pd.Timestamp, ("2026-12-23", "2026-12-24", "2026-12-31")), 25]
    assert d.parse(dict(stat="很抱歉，沒有符合條件的資料!")).dtypes.equals(d.NOTHING.dtypes)


def cases(*rows):
    """(公布日, 起日, 迄日, 撮合間隔)"""
    return pd.DataFrame([("2330", *row) for row in rows], columns=list(d.TYPES)).astype(d.TYPES)


def test_updates_resume_and_replace_revised_periods(tmp_path, monkeypatch):
    first, revised = cases(("2026-12-01", "2026-12-02", "2026-12-15", 5)), cases(("2026-12-01", "2026-12-02", "2026-12-16", 5))
    asked, replies = [], [first, d.NOTHING, revised, d.NOTHING]
    monkeypatch.setattr(d, "PATH", tmp_path / "dispositions.parquet")
    monkeypatch.setattr(d, "FIRST", pd.Timestamp("2026-06-01"))
    monkeypatch.setattr(d, "END", pd.Timestamp("2026-12-21").date())
    monkeypatch.setattr(d, "fetch_dispositions", lambda url, since, until: asked.append((since, until)) or replies.pop(0))
    d.update_dispositions()
    d.update_dispositions()
    assert [str(since.date()) for since, _ in asked] == ["2026-06-01"] * 2 + ["2026-11-01"] * 2 and {until for _, until in asked} == {pd.Timestamp("2026-12-21")}
    pd.testing.assert_frame_equal(d.dispositions(), revised)
    assert len(d.of("2330.TW", d.dispositions())) == 1 and d.of("2317.TW", d.dispositions()).empty


def test_refused_requests_are_reported(monkeypatch):
    monkeypatch.setattr(d.requests, "get", lambda *_, **__: type("Reply", (), dict(status_code=307))())
    with pytest.raises(requests.HTTPError):
        d.fetch_dispositions(next(iter(d.SOURCES)), pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-21"))


def test_inputs_know_a_disposition_only_after_it_is_announced():
    days = pd.bdate_range("2026-11-02", periods=40)  # 週一起
    following = days + pd.offsets.BDay()
    held = cases((days[9], days[10], days[14], 20), (days[13], days[14], days[16], 2))
    out = disposition_features(held, days, following)
    np.testing.assert_allclose(out.held_next[8:18], [0, 1, 1, 1, 1] + [np.log(3) / np.log(21)] * 3 + [0, 0])
    np.testing.assert_allclose(out.held_left[8:18] * 10, [0, 5, 4, 3, 2, 3, 2, 1, 0, 0])
    np.testing.assert_allclose(out.held_now[8:18], [0, 0, 1, 1, 1, 1, 1, 1, 1, 0])
    assert out.held_ends.to_numpy().nonzero()[0].tolist() == [16]  # 最後一天收盤後，下一個交易日恢復正常
    assert out.held_share.iloc[16] == pytest.approx(7 / 17) and out.held_share.iloc[36] == 0
    late = held.assign(announced=days[12])  # 公布以前看不到
    assert not disposition_features(late, days, following).held_next[:12].any()
    assert not disposition_features(d.NOTHING, days, following).to_numpy().any()
