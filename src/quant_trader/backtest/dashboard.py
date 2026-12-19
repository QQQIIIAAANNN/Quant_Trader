"""整合現有樣本外比較檔，離線輸出單檔儀表板。"""
import json
import math
from pathlib import Path

import pandas as pd


def _market_payload(directory: Path, market: str) -> dict:
    curves = {}
    stats = {}
    dates = None
    for profile in ("etf", "stocks"):
        prefix = f"{profile}_oos_compare"
        frame = pd.read_csv(directory / f"{prefix}_{market}_equity.csv", index_col="date")
        if not {"active", "etf_100"}.issubset(frame) or any(
            k != "active" and not (k.startswith("etf_") and k[4:].isdigit()) for k in frame
        ):
            raise ValueError(f"{market} 淨值欄位錯誤")
        summary = pd.read_csv(directory / f"{prefix}.csv")
        rows = summary[summary.market == market].set_index("strategy").loc[frame.columns]
        if not frame.index.is_monotonic_increasing or frame.index.has_duplicates or frame.isna().any().any():
            raise ValueError(f"{market} 淨值資料有缺漏或日期錯誤")
        if not ((rows.start == frame.index[0]) & (rows.end == frame.index[-1])).all():
            raise ValueError(f"{market} 淨值與摘要期間不同，請重跑 compare")
        if dates is not None and dates != frame.index.tolist():
            raise ValueError(f"{market} 兩組交易日不同，請重跑 compare")
        dates = frame.index.tolist()
        for column, series in frame.items():
            key = profile if column == "active" else column
            normalized = (series / series.iloc[0] * 100).round(5).tolist()
            if key in curves and curves[key] != normalized:
                raise ValueError(f"{market} 基準不一致，請使用相同快照")
            curves[key] = normalized
            stats[key] = json.loads(rows.loc[column].to_json())
    return {"dates": dates, "curves": curves, "stats": stats}


def write_dashboard(directory: Path) -> Path:
    payload = {m: _market_payload(directory, m) for m in ("TW", "US")}
    for name in ("summary", "calibration", "sensitivity"):
        table = directory / "trend" / f"{name}.csv"
        if table.exists():
            payload[name] = json.loads(pd.read_csv(table).to_json(orient="records"))
    ablation = directory / "validation" / "ablation.csv"
    if ablation.is_file():
        scores = pd.read_csv(ablation)
        reference = scores[(scores.period == "out_of_sample") & (scores.variant == "full")].set_index("market")
        for market in ("TW", "US"):
            active = payload[market]["stats"]["stocks"]
            if market not in reference.index or any(
                not math.isclose(active[k], reference.at[market, k], abs_tol=1e-8)
                for k in ("cagr", "max_drawdown", "sharpe")
            ):
                raise ValueError(f"{market} 個股基準與訊號拆解不一致，請以相同快照重跑 compare 和 research.ablation")
        payload["ablation"] = json.loads(scores.to_json(orient="records"))
    flows = directory / "stocks_oos_flows.csv"
    if flows.exists():
        payload["flows"] = json.loads(pd.read_csv(flows).to_json(orient="records"))
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    links = [("forecast.html", "K 線預測"), ("accuracy.html", "預測驗證"), ("monitor.html", "市場觀察")]
    navigation = [f'<a href="{file}" style="color:white">{label} ↗</a>'
                  for file, label in links if (directory / file).exists()]
    template = template.replace("<!--monitor-->", "　".join(navigation))
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    path = directory / "dashboard.html"
    path.write_text(template.replace("__DATA__", data), encoding="utf-8")
    return path
