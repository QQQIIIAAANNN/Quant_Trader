"""跨模組共用的資料模型。"""

from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum


class Market(str, Enum):
    TW = "TW"
    US = "US"


class Regime(str, Enum):
    RISK_ON = "RISK_ON"
    NEUTRAL = "NEUTRAL"
    RISK_OFF = "RISK_OFF"


class Setup(str, Enum):
    PULLBACK = "PULLBACK"
    BREAKOUT = "BREAKOUT"


class ExitReason(str, Enum):
    INITIAL_STOP = "INITIAL_STOP"
    TRAILING_STOP = "TRAILING_STOP"
    TREND_BREAK = "TREND_BREAK"
    TIME_STOP = "TIME_STOP"


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass(frozen=True)
class Candidate:
    """收盤後產生、次日開盤進場的候選標的。"""

    ticker: str
    market: Market
    setup: Setup
    score: float
    atr: float
    chain: str | None = None


@dataclass
class Position:
    ticker: str
    market: Market
    shares: int
    entry_date: date
    entry_price: float
    stop_price: float
    highest_close: float
    chain: str | None = None
    holding_days: int = 0


@dataclass(frozen=True)
class Order:
    ticker: str
    market: Market
    side: Side
    shares: int


@dataclass(frozen=True)
class Trade:
    """一筆完整的進出場紀錄。"""

    ticker: str
    market: Market
    shares: int
    entry_date: date
    entry_price: float
    exit_date: date
    exit_price: float
    exit_reason: ExitReason
    cost: float

    @property
    def pnl(self) -> float:
        return (self.exit_price - self.entry_price) * self.shares - self.cost


@dataclass(frozen=True)
class NewsItem:
    ticker: str
    published_at: datetime  # 台北時間
    title: str
    source: str
    url: str = ""
