"""L5 消息面：用 Claude 替新聞標題打分，存檔後轉成每日情緒分數與否決旗標。

打分結果一律落地存檔；回測只讀存檔，不呼叫 LLM（結果可重現）。
"""

import logging
from datetime import date, datetime, timedelta, timezone
from itertools import groupby
from pathlib import Path
from typing import Literal

import anthropic
import pandas as pd
from pydantic import BaseModel

from quant_trader.config import market_of
from quant_trader.models import SESSION_CLOSE, NewsItem

log = logging.getLogger(__name__)

EventType = Literal["earnings", "guidance", "order", "product", "lawsuit", "capital", "macro", "other"]
SCORE_COLUMNS = ["ticker", "published_at", "scored_at", "trade_date", "sentiment", "event_type", "title", "url"]

SYSTEM_PROMPT = """You rate how each news headline affects the stock price of the named company or ETF over the next 1-4 weeks.
sentiment: a number from -1 (clearly negative) to 1 (clearly positive). Use 0 when the headline is neutral, unrelated to this stock, or old news.
event_type: earnings, guidance, order (contracts or customer wins), product, lawsuit (litigation or regulatory action), capital (share issuance, convertible bonds or other dilution), macro (rates, economy, broad market), or other.
Return exactly one score for every headline, using its index."""


class HeadlineScore(BaseModel):
    index: int
    sentiment: float
    event_type: EventType


class HeadlineScores(BaseModel):
    scores: list[HeadlineScore]


# ---------- 打分（會呼叫 API）----------


def score_news(
    items: list[NewsItem],
    output_dir: Path,
    params: dict,
    names: dict[str, str],
    client: anthropic.Anthropic | None = None,
) -> pd.DataFrame:
    """只替尚未打過分的新聞（以 ticker + 網址判斷）打分，存進 output_dir/<今天>.csv 並回傳新增的分數。"""
    scored = _read_scores(output_dir)
    done = set(zip(scored["ticker"], scored["url"]))
    pending = []
    for item in items:
        key = (item.ticker, item.url)
        if key not in done:
            pending.append(item)
            done.add(key)
    pending.sort(key=lambda i: i.ticker)
    if not pending:
        return pd.DataFrame(columns=SCORE_COLUMNS)

    client = client or anthropic.Anthropic()
    rows = []
    for ticker, group in groupby(pending, key=lambda i: i.ticker):
        group = list(group)
        for start in range(0, len(group), params["batch_size"]):
            batch = group[start : start + params["batch_size"]]
            rows += _score_batch(client, params["model"], names.get(ticker, ticker), batch)

    new_scores = pd.DataFrame(rows, columns=SCORE_COLUMNS)
    _append_scores(new_scores, output_dir)
    return new_scores


def _score_batch(client: anthropic.Anthropic, model: str, name: str, batch: list[NewsItem]) -> list[dict]:
    headlines = "\n".join(f"{index}. {item.title}" for index, item in enumerate(batch))
    response = client.beta.messages.parse(
        model=model,
        max_tokens=8000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Stock: {batch[0].ticker} ({name})\nHeadlines:\n{headlines}"}],
        output_format=HeadlineScores,
    )
    if response.stop_reason == "refusal" or response.parsed_output is None:
        log.warning("%s：%d 則新聞未取得評分（%s）", batch[0].ticker, len(batch), response.stop_reason)
        return []

    rows = []
    scored_at = datetime.now(timezone.utc)
    seen = set()
    for score in response.parsed_output.scores:
        if score.index in seen or not 0 <= score.index < len(batch):
            continue
        seen.add(score.index)
        item = batch[score.index]
        rows.append(
            {
                "ticker": item.ticker,
                "published_at": item.published_at.isoformat(),
                "scored_at": scored_at.isoformat(),
                "trade_date": trade_date(item, scored_at).isoformat(),
                "sentiment": max(-1.0, min(1.0, score.sentiment)),
                "event_type": score.event_type,
                "title": item.title,
                "url": item.url,
            }
        )
    return rows


def trade_date(item: NewsItem, scored_at: datetime | None = None) -> date:
    """新聞最早能影響哪一天的收盤決策：該市場收盤後才發布或完成評分的，歸到下一天。

    遇到週末或假日，對齊日曆時會再順延到下一個交易日。
    """
    zone, close = SESSION_CLOSE[market_of(item.ticker)]
    local = max(item.published_at, scored_at or item.published_at).astimezone(zone)
    return local.date() + timedelta(days=1) if local.time() >= close else local.date()


# ---------- 存取 ----------


def _append_scores(scores: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{date.today()}.csv"
    if path.exists():
        scores = pd.concat([pd.read_csv(path), scores])
    scores.to_csv(path, index=False)


def load_scores(output_dir: Path) -> pd.DataFrame:
    """回測只採有評分時間的新聞。舊檔仍用來避免重複付費。"""
    scores = _read_scores(output_dir)
    valid = scores.reindex(columns=SCORE_COLUMNS).dropna(subset=["scored_at"])
    if len(valid) != len(scores):
        log.warning("排除 %d 則沒有評分時間的舊新聞", len(scores) - len(valid))
    return valid


def _read_scores(output_dir: Path) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in sorted(output_dir.glob("*.csv"))] if output_dir.exists() else []
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=SCORE_COLUMNS)
    return pd.concat(frames).drop_duplicates(subset=["ticker", "url"], keep="first").reset_index(drop=True)


# ---------- 轉成每日訊號（純計算）----------


def daily_sentiment(scores: pd.DataFrame, calendar: pd.DatetimeIndex, params: dict) -> dict[str, pd.DataFrame]:
    """各標的對齊到交易日曆的情緒訊號。

    score：近 lookback_days 個交易日內新聞的平均分數（無新聞為 0）。
    veto：同期間有分數 ≤ veto_score 的新聞，或出現 veto_events 事件。
    """
    if scores.empty:
        return {}
    frame = scores.assign(day=_align_to_calendar(pd.to_datetime(scores["trade_date"]), calendar))
    frame = frame.dropna(subset=["day"])
    frame["bad"] = (frame["sentiment"] <= params["veto_score"]) | frame["event_type"].isin(params["veto_events"])
    window = params["lookback_days"]

    result = {}
    for ticker, news in frame.groupby("ticker"):
        daily = news.groupby("day").agg(total=("sentiment", "sum"), count=("sentiment", "size"), bad=("bad", "any"))
        daily["bad"] = daily["bad"].astype(int)
        daily = daily.reindex(calendar, fill_value=0)
        total = daily["total"].rolling(window, min_periods=1).sum()
        count = daily["count"].rolling(window, min_periods=1).sum()
        result[ticker] = pd.DataFrame(
            {
                "score": (total / count.where(count > 0)).fillna(0.0),
                "veto": daily["bad"].rolling(window, min_periods=1).max().astype(bool),
            }
        )
    return result


def _align_to_calendar(days: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """對到當天或之後最近的交易日；超出日曆範圍的為 NaT。"""
    positions = calendar.searchsorted(days.to_numpy())
    aligned = [calendar[p] if p < len(calendar) else pd.NaT for p in positions]
    return pd.Series(aligned, index=days.index, dtype=calendar.dtype)
