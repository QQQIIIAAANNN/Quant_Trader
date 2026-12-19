"""跨模組共用的資料模型。"""

from dataclasses import dataclass, field
from datetime import date, datetime, time
from enum import Enum
from zoneinfo import ZoneInfo

import pandas as pd


class Market(str, Enum):
    TW = "TW"
    US = "US"


# 各市場時區與收盤時間
SESSION_CLOSE = {
    Market.TW: (ZoneInfo("Asia/Taipei"), time(13, 30)),
    Market.US: (ZoneInfo("America/New_York"), time(16, 0)),
}


class Regime(str, Enum):
    RISK_ON = "RISK_ON"
    NEUTRAL = "NEUTRAL"
    RISK_OFF = "RISK_OFF"


class Setup(str, Enum):
    TREND = "TREND"
    MACD = "MACD"
    PULLBACK = "PULLBACK"
    BREAKOUT = "BREAKOUT"
    BB_BREAKOUT = "BB_BREAKOUT"
    BB_PULLBACK = "BB_PULLBACK"
    KD_CROSS = "KD_CROSS"
    CANDLE = "CANDLE"


class ExitReason(str, Enum):
    INITIAL_STOP = "INITIAL_STOP"
    TRAILING_STOP = "TRAILING_STOP"
    TREND_BREAK = "TREND_BREAK"
    TIME_STOP = "TIME_STOP"
    KD_DEAD = "KD_DEAD"
    MACD_DEAD = "MACD_DEAD"
    BB_MID_BREAK = "BB_MID_BREAK"
    BEARISH_CANDLE = "BEARISH_CANDLE"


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
    shares: int | float  # 模擬盤含息再投資後可有零股
    entry_date: date
    entry_price: float
    entry_cost: float
    initial_stop: float
    stop_price: float
    highest_close: float
    last_price: float
    chain: str | None = None
    holding_days: int = 0
    last_price_day: date | None = None

    @property
    def market_value(self) -> float:
        return self.shares * self.last_price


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
    shares: int | float  # 模擬盤含息再投資後可有零股
    entry_date: date
    entry_price: float
    exit_date: date
    exit_price: float
    exit_reason: ExitReason
    cost: float
    holding_days: int

    @property
    def pnl(self) -> float:
        return (self.exit_price - self.entry_price) * self.shares - self.cost


@dataclass(frozen=True)
class Fill:
    """一次成交（買或賣）。reason：進場型態或出場原因。"""

    day: date
    ticker: str
    side: Side
    shares: int | float  # 模擬盤含息再投資後可有零股
    price: float
    cost: float
    reason: str


@dataclass(frozen=True)
class Snapshot:
    """收盤後的帳戶快照。"""

    day: date
    equity: float
    exposure: float


@dataclass(frozen=True)
class PlannedEntry:
    """收盤後排定、次日開盤執行的買進。regime 為訊號日的總經環境（決定曝險上限）。"""

    candidate: Candidate
    regime: Regime
    reference_close: float | None = None


@dataclass(frozen=True)
class NewsItem:
    ticker: str
    published_at: datetime  # 台北時間
    title: str
    source: str
    url: str = ""


@dataclass
class MarketData:
    """單一市場回測所需的全部資料，皆已對齊到該市場的交易日曆。"""

    market: Market
    calendar: pd.DatetimeIndex
    bars: dict[str, pd.DataFrame]  # 標的 → 日 K + 指標 + 型態布林欄
    regime: pd.Series  # 日期 → Regime
    chain: dict[str, pd.Series]  # 標的 → 所屬產業鏈強度（取最大）
    primary_chain: dict[str, str | None]
    benchmark: pd.Series  # 基準收盤價
    chips: dict[str, pd.Series] = field(default_factory=dict)  # 台股標的 → 籌碼分數（已延後一日）
    sentiment: dict[str, pd.DataFrame] = field(default_factory=dict)  # 標的 → 欄位 score, veto
