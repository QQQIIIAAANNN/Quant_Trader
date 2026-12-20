"""固定同一批行情，每天重啟模擬盤，逐筆核對。"""

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from quant_trader.backtest.core import load_core
from quant_trader.backtest.sleeve import group_signals, run_portfolio
from quant_trader.config import CONFIG_DIR, load_yaml
from quant_trader.execution.paper_core import advance
from quant_trader.strategy.candidates import read_events
from quant_trader.strategy.momentum import candidates


def verify(cfg, days, frame, sleeves):
    cfg = dict(cfg, period=(days[0], days[-1]), sleeves=sleeves)
    frame = frame[frame.sleeve.isin(sleeves) & frame.date.isin(days)]
    expected = run_portfolio(frame, cfg)
    groups = group_signals(frame, cfg)
    with TemporaryDirectory() as directory:
        for day in days:
            actual = advance(Path(directory) / "account.json", cfg, groups, day)
        assert actual["fills"] == expected.fills
        assert [r["equity"] for r in actual["history"]] == expected.equity.tolist()
        print(cfg["market"], sleeves, days[0], days[-1], len(actual["fills"]), expected.equity.iloc[-1])


def replay():
    paper = load_yaml(CONFIG_DIR / "settings_paper.yaml")
    for cfg in load_core(date(2026, 12, 18), date(2024, 1, 1)):
        days = cfg["calendar"][-20:]
        frame = candidates(cfg, paper["momentum"])
        verify(cfg, days, frame, ["M"])
        market = cfg["market"]
        active = paper["sleeves"][market]
        if "E1" in active:
            earlier = cfg["calendar"][-40:-20]
            events = read_events(market, "E1", earlier[0], days[-1])
            frame = pd.concat([frame, events], ignore_index=True)
            verify(cfg, earlier, frame, active)
            verify(cfg, days, frame, active)


if __name__ == "__main__":
    replay()
