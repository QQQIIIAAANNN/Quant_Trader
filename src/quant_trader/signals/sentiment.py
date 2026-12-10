"""L5 消息面：LLM 結構化打分與否決規則。"""

from pathlib import Path

import pandas as pd

from quant_trader.models import NewsItem


def score_news(items: list[NewsItem], output_dir: Path) -> pd.DataFrame:
    """LLM 打分並落地存檔。

    回傳欄位：ticker, trade_date, sentiment, event_type。
    收盤後發布的新聞，trade_date 歸到下一交易日。
    """
    raise NotImplementedError("T16")


def load_scores(output_dir: Path) -> pd.DataFrame:
    """回測專用：只讀存檔，不呼叫 LLM。"""
    raise NotImplementedError("T16")


def is_vetoed(scores: pd.DataFrame, params: dict) -> pd.Series:
    """近 N 日最低分 ≤ 門檻，或出現否決事件。"""
    raise NotImplementedError("T16")
