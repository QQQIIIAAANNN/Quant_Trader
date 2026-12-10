"""券商介面。實作：PaperBroker、ShioajiBroker（台股）、AlpacaBroker（美股）。"""

from typing import Protocol

from quant_trader.models import Order, Position


class Broker(Protocol):
    def cash(self) -> float: ...

    def positions(self) -> list[Position]: ...

    def place_order(self, order: Order) -> str:
        """送出市價單，回傳委託編號。"""
        ...
