import pandas as pd
import pytest

from quant_trader.data import dividends


def test_reference_price_takes_off_the_announced_dividend(monkeypatch):
    """核對證交所公布的參考價：9945（2011）現金 1 元、9910（2016）現金 5 元加股票 1.2 元。"""
    told = pd.DataFrame([("2016-07-26", "2016-07-26", 5.0, 0.0, 1.2, 0.0), ("2016-08-10", "", 9.0, 0.0, 0.0, 0.0)], columns=["CashExDividendTradingDate", "StockExDividendTradingDate", *dividends.SOURCES["Cash"], *dividends.SOURCES["Stock"]])
    asked = []
    monkeypatch.setattr(dividends, "finmind", lambda dataset, **about: asked.append(about) or told)
    assert 167 * dividends.reference_ratio("9910.TW", 167, pd.Timestamp("2016-07-26")) == pytest.approx(144.64, abs=0.01)
    assert dividends.reference_ratio("9910.TW", 167, pd.Timestamp("2016-07-27")) == 1
    assert asked[0] == dict(data_id="9910", start_date="2016-07-26")
    monkeypatch.setattr(dividends, "finmind", lambda *_, **__: pd.DataFrame())
    assert dividends.reference_ratio("9910.TW", 167, pd.Timestamp("2016-07-26")) == 1
