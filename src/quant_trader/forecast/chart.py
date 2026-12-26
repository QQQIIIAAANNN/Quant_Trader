"""把損失曲線畫成 docs/loss_{版本}.svg；每段期間一格，訓練樣本與檢查期用同一把尺。

    python -m quant_trader.forecast.chart features
"""

import argparse
import json

from quant_trader.config import FORECAST as CFG
from quant_trader.config import resolve_path
from quant_trader.forecast.train import LIVE, REPORTS, settings

PANEL, HEIGHT, GAP = 160, 200, 28  # 每格的寬、高與間距
LEFT, TOP, BOTTOM, RIGHT = 52, 96, 44, 16
LINES = dict(train=("訓練", "#257de0"), check=("檢查", "#f47230"))
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def text(x, y, content, size=12, fill=MUTED, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{content}</text>'


def panel(left, title, history, low):
    """單一期間：損失以第 0 輪（還沒訓練的對照）為 100。"""
    share = {name: [100 * h[name] / history[0][name] for h in history] for name in LINES}
    last = history[-1]["epoch"]

    def height(value):
        return TOP + (100 - value) / (100 - low) * HEIGHT

    parts = [text(left, 48, title, 14, INK, weight=600)]
    for level in range(low, 101):
        parts.append(f'<line x1="{left}" x2="{left + PANEL}" y1="{height(level):.1f}" y2="{height(level):.1f}" stroke="{GRID}"/>')
    for epoch in (0, last // 2, last):
        parts.append(text(left + PANEL * epoch / last, TOP + HEIGHT + 18, epoch, anchor="middle"))
    for k, (name, (label, color)) in enumerate(LINES.items()):
        points = [(left + PANEL * h["epoch"] / last, height(v)) for h, v in zip(history, share[name])]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        parts.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        parts.append(f'<circle cx="{points[-1][0]:.1f}" cy="{points[-1][1]:.1f}" r="4" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>')
        parts.append(f'<circle cx="{left + 4 + 88 * k}" cy="68" r="4" fill="{color}"/>')
        parts.append(text(left + 13 + 88 * k, 72, f"{label} −{100 - share[name][-1]:.1f}%"))
    return parts, height


def draw(histories, start):
    """histories：每段檢查期的名稱 → 訓練紀錄；start：當作 100 的對照。"""
    lowest = min(100 * h[name] / rows[0][name] for rows in histories.values() for h in rows for name in LINES)
    low, width = int(lowest), LEFT + len(histories) * (PANEL + GAP) - GAP + RIGHT
    parts = [text(LEFT, 22, f"損失（{start} = 100）")]
    for k, (title, history) in enumerate(histories.items()):
        shapes, height = panel(LEFT + k * (PANEL + GAP), title, history, low)
        parts += shapes
    parts += [text(LEFT - 10, height(level) + 4, level, anchor="end") for level in range(low, 101)]
    parts.append(text(LEFT, TOP + HEIGHT + 36, "訓練輪數"))
    total = TOP + HEIGHT + BOTTOM
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{total}" viewBox="0 0 {width} {total}" '
        f'font-family="system-ui, \'Microsoft JhengHei\', \'Noto Sans TC\', sans-serif">'
        f'<rect width="100%" height="100%" fill="{SURFACE}"/>{"".join(parts)}</svg>\n'
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=list(CFG["runs"]))
    run, histories = parser.parse_args().run, {}
    for period, dates in CFG["periods"].items():
        path = REPORTS / run / period / "history.json"
        if period != LIVE and path.exists():
            first, last = (str(d)[:7].replace("-", "/") for d in dates["check"])
            histories[f"{first}–{last}"] = json.loads(path.read_text(encoding="utf-8"))
    out = resolve_path(f"docs/loss_{run}.svg")
    start = "開盤價加歷史波動" if settings(run)["opened"] else "只用歷史波動推估"
    out.write_text(draw(histories, start), encoding="utf-8", newline="\n")
    print(out)


if __name__ == "__main__":
    main()
