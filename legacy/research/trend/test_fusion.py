import numpy as np
import pandas as pd
import pytest

from research.trend.filings import parse_reports
from research.trend.fusion import QUALITY, compare, eps_adjusted, tw_ratios, valuation
from research.trend.fundamentals import asof_signal


def test_financial_report_publication_and_amended_status():
    cells = ["2330", "台積電", "財務報告書", "", "", "", "", "202502_2330_AI1.pdf", "", "114/08/14 16:33", "無"]
    html = "<table><tr>" + "".join(f"<td>{x}</td>" for x in cells) + "</tr></table>"
    row, = parse_reports(html, "2330")
    assert row == dict(end=pd.Timestamp("2025-06-30"), available=pd.Timestamp("2025-08-14"), original=True)
    assert not parse_reports(html.replace("無", "更正"), "2330")[0]["original"]
    assert not parse_reports(html.replace("AI1.pdf", "AI1Xpdf"), "2330")
    assert not parse_reports(html, "2317")
    dates = pd.to_datetime(["2025-08-14", "2025-08-15", "2026-04-01"])
    assert asof_signal(dates, pd.DataFrame([row]), 150).end.isna().tolist() == [True, False, True]


def test_same_period_cash_conversion_and_yoy():
    dates = pd.to_datetime(["2024-03-31", "2024-06-30", "2025-03-31", "2025-06-30", "2025-12-31"])
    source = pd.DataFrame(dict(revenue=[20, 40, 22, 38, 50], profit=[2, 3, 5, 4, 5],
                               available=dates + pd.Timedelta(days=30)), index=dates)
    result = tw_ratios(source)
    assert result.income.iloc[:4].tolist() == [2, 5, 5, 9] and pd.isna(result.income.iloc[-1])
    assert result.growth.iloc[2:4].tolist() == pytest.approx([.1, -.05])
    assert pd.isna(result.growth.iloc[-1])


def test_valuation_prior_window_and_splits():
    reports = pd.DataFrame(dict(eps=[10., 2.], available=pd.to_datetime(["2020-01-01", "2022-01-01"])))
    splits = pd.DataFrame(dict(report_date=["2021-12-31"], split_factor=["5:1"]))
    assert eps_adjusted(reports, splits).tolist() == [2., 2.]
    signal = valuation(pd.Series([20.] * QUALITY["pe_min"] + [100., 10., -1.]))
    assert signal.iloc[:QUALITY["pe_min"]].isna().all()
    assert signal.iloc[-3:].tolist() == [0., 1., 0.]


def test_comparison_excludes_unknown_and_pairs_same_days():
    df = pd.DataFrame(dict(date=[1, 1, 2, 1], growth=[1, 0, 0, 1], cash=[1, 1, 1, np.nan], leverage=1,
                           valuation=1, net=[.2, -.1, -.4, .8], worst=[-.01, -.1, -.4, 0.],
                           severe=[False, True, True, False]))
    row = compare(df).set_index("filter").loc["combined"]
    assert (row.complete, row.kept, row.paired_days) == (3, 1, 1)
    assert row.base_severe == .5 and row.kept_severe == 0 and row.base_net == pytest.approx(.05)
    assert row.total_severe == row.rejected_severe == 2
