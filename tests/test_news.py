from datetime import date, datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd

from quant_trader.data.news import load_news, parse_rss, save_news
from quant_trader.models import NewsItem
from quant_trader.signals.sentiment import HeadlineScore, HeadlineScores, daily_sentiment, score_news, trade_date
from quant_trader.strategy.selection import select_candidates

TAIPEI = ZoneInfo("Asia/Taipei")
PARAMS = {"model": "test", "batch_size": 2, "lookback_days": 3, "veto_score": -0.6, "veto_events": ["lawsuit"]}

RSS = """<rss><channel>
<item><title>台積電法說會優於預期 - 經濟日報</title><link>https://a</link>
<pubDate>Wed, 09 Dec 2026 06:00:00 GMT</pubDate><source url="x">經濟日報</source></item>
<item><title>沒有日期的新聞</title><link>https://b</link></item>
</channel></rss>"""


def news(ticker: str, hour: int, url: str, day: int = 9) -> NewsItem:
    return NewsItem(ticker, datetime(2026, 12, day, hour, tzinfo=TAIPEI), f"title {url}", "src", url)


def test_parse_rss_strips_source_and_skips_undated():
    [item] = parse_rss(RSS, "2330.TW")
    assert item.title == "台積電法說會優於預期"
    assert item.source == "經濟日報"
    assert item.published_at.hour == 14  # 06:00 GMT → 台北 14:00


def test_save_and_load_news_dedupes_by_url(tmp_path):
    save_news([news("2330.TW", 9, "u1")], tmp_path, date(2026, 12, 9))
    save_news([news("2330.TW", 9, "u1"), news("2330.TW", 10, "u2")], tmp_path, date(2026, 12, 10))
    assert [n.url for n in load_news(tmp_path)] == ["u1", "u2"]


def test_trade_date_moves_after_close_news_to_next_day():
    assert trade_date(news("2330.TW", 13, "a")) == date(2026, 12, 9)
    assert trade_date(news("2330.TW", 14, "a")) == date(2026, 12, 10)
    # 台北 12/10 03:00 = 紐約 12/9 14:00，美股尚未收盤
    assert trade_date(news("NVDA", 3, "a", day=10)) == date(2026, 12, 9)


def test_daily_sentiment_rolls_score_and_veto():
    calendar = pd.bdate_range("2026-12-07", periods=6)  # 一 ~ 下週一
    scores = pd.DataFrame(
        {
            "ticker": ["2330.TW", "2330.TW", "2330.TW"],
            "trade_date": ["2026-12-07", "2026-12-08", "2026-12-12"],  # 12/12 週六 → 12/14
            "sentiment": [0.8, 0.2, -0.7],
            "event_type": ["earnings", "other", "other"],
        }
    )
    signal = daily_sentiment(scores, calendar, PARAMS)["2330.TW"]
    assert signal["score"].round(2).tolist() == [0.8, 0.5, 0.5, 0.2, 0.0, -0.7]
    assert signal["veto"].tolist() == [False, False, False, False, False, True]


class FakeMessages:
    def __init__(self):
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        count = kwargs["messages"][0]["content"].count("\n")  # 每則標題一行
        scores = [HeadlineScore(index=i, sentiment=1.5, event_type="order") for i in range(count)]
        return SimpleNamespace(stop_reason="end_turn", parsed_output=HeadlineScores(scores=scores))


def test_score_news_batches_and_skips_scored(tmp_path):
    messages = FakeMessages()
    client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    items = [news("2330.TW", 9, f"u{i}") for i in range(3)]

    first = score_news(items, tmp_path, PARAMS, {"2330.TW": "台積電"}, client)
    assert len(messages.calls) == 2  # batch_size 2 → 兩批
    assert first["sentiment"].tolist() == [1.0, 1.0, 1.0]  # 超出範圍的分數被截斷
    assert "台積電" in messages.calls[0]["messages"][0]["content"]

    second = score_news(items, tmp_path, PARAMS, {}, client)
    assert second.empty and len(messages.calls) == 2


def test_veto_removes_candidate(synthetic_data):
    dataset, settings = synthetic_data
    data = next(d for d in dataset.values() if d.market.value == "US")
    day = next(d for d in data.calendar if select_candidates(data, d, set(), settings))
    ticker = select_candidates(data, day, set(), settings)[0].ticker

    data.sentiment[ticker] = pd.DataFrame({"score": 0.0, "veto": True}, index=data.calendar)
    assert ticker not in [c.ticker for c in select_candidates(data, day, set(), settings)]


def test_save_news_merges_same_day(tmp_path):
    day = date(2026, 12, 9)
    save_news([news("2330.TW", 9, "u1")], tmp_path, day)
    save_news([news("SPY", 9, "u2")], tmp_path, day)
    assert {n.ticker for n in load_news(tmp_path)} == {"2330.TW", "SPY"}


def test_scoring_time_deduplication_and_old_archives(tmp_path):
    from quant_trader.signals.sentiment import load_scores

    item = news("2330.TW", 9, "unique")
    assert trade_date(item, datetime(2026, 12, 9, 13, 30, tzinfo=TAIPEI)) == date(2026, 12, 10)
    client = SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages()))
    scored = score_news([item, item], tmp_path, PARAMS, {}, client)
    assert len(scored) == len(load_scores(tmp_path)) == 1
    assert scored.scored_at.notna().all()
    scored.drop(columns="scored_at").to_csv(next(tmp_path.glob("*.csv")), index=False)
    assert load_scores(tmp_path).empty
    assert score_news([item], tmp_path, PARAMS, {}, client).empty
    assert len(client.beta.messages.calls) == 1
