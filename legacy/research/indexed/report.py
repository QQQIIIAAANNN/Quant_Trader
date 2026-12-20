"""輸出可離線切換市場、驗證區間和預測天數的研究報告。"""
import json
from pathlib import Path

import pandas as pd

from research.indexed.encode import CFG, OUT


def render():
    data = {}
    for name in ["summary", "risk", "annual", "paired", "latest"]:
        frame = pd.read_csv(OUT / f"{name}.csv")
        if name == "annual":
            frame = frame[frame.method.isin(["stock", "indexed"])]
        data[name] = json.loads(frame.to_json(orient="records", double_precision=8))
    data["config"] = CFG
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (OUT / "index.html").write_text(template.replace("__PAYLOAD__", payload), encoding="utf-8")


if __name__ == "__main__":
    render()
