"""固定同一批行情，每天重啟模擬盤，逐筆核對。"""

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from quant_trader.backtest.core import load_core
from quant_trader.backtest.sleeve import group_signals, run_sleeve
from quant_trader.config import CONFIG_DIR, load_yaml
from quant_trader.execution.paper_core import advance
from quant_trader.strategy.momentum import candidates


def replay():
    paper = load_yaml(CONFIG_DIR / "settings_paper.yaml")
    for cfg in load_core(date(2026, 12, 18), date(2024, 1, 1)):
        days = cfg["calendar"][-20:]
        cfg.update(period=(days[0], days[-1]), sleeves=["M"])
        frame = candidates(cfg, paper["momentum"])
        expected = run_sleeve(frame, cfg)
        groups = group_signals(frame, cfg)
        with TemporaryDirectory() as directory:
            for day in days:
                actual = advance(Path(directory) / "account.json", cfg, groups, day)
            assert actual["fills"] == expected.fills
            assert [r["equity"] for r in actual["history"]] == expected.equity.tolist()
            print(cfg["market"], days[0], days[-1], len(actual["fills"]), expected.equity.iloc[-1])


if __name__ == "__main__":
    replay()
