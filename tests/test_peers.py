import numpy as np
import pandas as pd
import pytest

from quant_trader.forecast.peers import WINDOW, peer_moves

DAYS, STOCKS = WINDOW + 100, 60


@pytest.fixture
def table():
    """兩個類股各 30 檔：同類股一起跳空，另有各自的雜訊；報價只有每類的前 10 檔。"""
    rng = np.random.default_rng(0)
    sectors = np.repeat(rng.normal(0, 0.01, (DAYS, 2)), STOCKS // 2, axis=1)
    days, names = pd.bdate_range("2020-01-01", periods=DAYS), [f"S{i}" for i in range(STOCKS)]
    gaps = pd.DataFrame(sectors + rng.normal(0, 0.004, sectors.shape), days, names)
    quotes = (gaps + rng.normal(0, 0.001, gaps.shape))[[f"S{i}" for i in (*range(10), *range(30, 40))]]
    return gaps, quotes


def test_stocks_without_quotes_follow_their_own_sector(table):
    gaps, quotes = table
    out = peer_moves(gaps, quotes)
    assert out.iloc[:WINDOW].isna().to_numpy().all()
    late = slice(WINDOW, None)
    assert np.corrcoef(out.S20[late], gaps.S20[late])[0, 1] > 0.85
    assert abs(np.corrcoef(out.S20[late], out.S50[late])[0, 1]) < 0.3


def test_estimates_use_only_the_past_and_exclude_the_own_quote(table):
    gaps, quotes = table
    out, today = peer_moves(gaps, quotes), gaps.index[WINDOW + 50]
    later = gaps.copy()
    later[today:] = 0.5  # 當天與之後的實際跳空還不知道
    np.testing.assert_allclose(peer_moves(later, quotes).loc[:today], out.loc[:today])
    wrong = quotes.copy()
    wrong.loc[today, "S0"] += 0.05
    changed = peer_moves(gaps, wrong).loc[today]
    assert changed.S0 == pytest.approx(out.S0[today], abs=1e-4)  # 自己的報價只間接影響其他股票的權重
    assert abs(changed.S20 - out.S20[today]) > 1e-4


def test_news_about_one_company_hardly_moves_the_others(table):
    gaps, quotes = table
    before, today = peer_moves(gaps, quotes), gaps.index[WINDOW + 50]

    def pull(jump):
        moved = quotes.copy()
        moved.loc[today, "S0"] += jump
        return abs(peer_moves(gaps, moved).S20[today] - before.S20[today])

    assert pull(0.05) < 3 * pull(0.005)  # 跳空大十倍，影響遠小於十倍


def test_days_without_any_quote_are_left_blank(table):
    gaps, quotes = table
    quotes.iloc[WINDOW + 7] = np.nan
    out = peer_moves(gaps, quotes)
    assert out.iloc[WINDOW + 7].isna().all() and out.iloc[WINDOW + 8].notna().all()
