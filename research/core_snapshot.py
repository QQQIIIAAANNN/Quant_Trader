"""驗證核心股票池與固定行情快照，輸出本機覆蓋清單。"""

import pandas as pd

from quant_trader.backtest.core import END, load_core
from quant_trader.config import CONFIG_DIR, load_yaml, resolve_path


def validate(universe):
    for market, expected in (("TW", 200), ("US", 101)):
        item = universe["markets"][market]
        names = item["symbols"]
        if (
            len(set(names)) != expected
            or len(names) != expected
            or set(names) != set(item["sectors"])
        ):
            raise ValueError(f"{market} 代號與產業清單不一致")
        if market == "TW" and any(
            s.startswith(("00", "91")) or not s.endswith((".TW", ".TWO")) for s in names
        ):
            raise ValueError("台股含 ETF、存託憑證或未知市場")
        if market == "US" and not {"GOOG", "GOOGL"} <= set(names):
            raise ValueError("缺少 Alphabet 股別")


def audit():
    universe = load_yaml(CONFIG_DIR / "universe_core.yaml")
    validate(universe)
    rows = []
    for data in load_core():
        for s, b in data["bars"].items():
            dates = b.close.dropna().index
            if dates.empty or dates.max().date() > END or not dates.is_unique:
                raise ValueError(f"{s} 無有效快照")
            rows.append(
                dict(
                    market=data["market"],
                    symbol=s,
                    first=dates.min(),
                    last=dates.max(),
                    sessions=len(dates),
                    no_open=int((b.close.notna() & b.open.isna()).sum()),
                )
            )
    table = pd.DataFrame(rows)
    folder = resolve_path("reports/selection")
    folder.mkdir(exist_ok=True, parents=True)
    table.to_csv(folder / "core_coverage.csv", index=False)
    print(
        table.groupby("market").agg(
            {
                "symbol": "count",
                "first": ["min", "max"],
                "last": "min",
                "no_open": "sum",
            }
        )
    )


if __name__ == "__main__":
    audit()
