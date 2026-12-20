"""整合現有樣本外比較檔，離線輸出單檔儀表板。"""
import hashlib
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


def _screen_rows(snapshot: Path, forecast: str) -> list | None:
    """只合併相同產生時間、相同標的的版本。獨立報表可不含盤後篩選。"""
    if not snapshot.is_file():
        return None
    _, marker, source = forecast.partition("const payload=")
    if not marker:
        return None
    try:
        chart, _ = json.JSONDecoder().raw_decode(source.lstrip())
        content = snapshot.read_bytes()
        screen = json.loads(content)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(chart, dict) or not isinstance(screen, dict):
        return None
    digest = chart.get("screen_sha256")
    if digest is not None and digest != hashlib.sha256(content).hexdigest():
        return None
    stamp = screen.get("generated")
    if not isinstance(stamp, str) or not stamp.strip() or chart.get("generated") != stamp:
        return None
    rows, entries = screen.get("rows"), chart.get("entries")
    if not isinstance(rows, list) or not isinstance(entries, dict) or len(entries) != len(rows):
        return None
    # 逐一取出預測頁中的標的，同時防止同一列被重複計入。
    remaining = entries.copy()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("symbol"), str):
            return None
        item = remaining.pop(row["symbol"], None)
        if not isinstance(item, dict) or not isinstance(item.get("live"), dict):
            return None
        if row.get("market") not in ("TW", "US") or item.get("market") != row["market"]:
            return None
        if not row.get("day") or item["live"].get("day") != row["day"]:
            return None
        if digest:
            if item.get("name") != row.get("name") or item["live"].get("last") != row.get("last"):
                return None
            continue
        # 相容舊版同時含篩選內容的預測頁。
        if any(item.get(k) != row.get(k) for k in ("quality", "signals", "profile", "name", "sector")):
            return None
        if any(item["live"].get(k) != row.get(k) for k in ("last", "momentum", "trend", "liquid")):
            return None
    return rows


def write_dashboard(directory: Path) -> Path:
    payload = {m: _market_payload(directory, m) for m in ("TW", "US")}
    for name in ("summary", "calibration", "sensitivity", "long_term"):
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
    # 內嵌各頁，下載後即使只有這個檔案也能切換。頁面各有獨立 JS 與 CSS。
    pages = {}
    for name in ("forecast", "monitor", "accuracy"):
        page = directory / f"{name}.html"
        if page.is_file():
            pages[name] = page.read_text(encoding="utf-8")
    for filename in ("research_latest.html", "research.html"):
        report = directory / "broad" / filename
        if report.is_file():
            pages["broad"] = report.read_text(encoding="utf-8")
            break
    indexed = directory / "indexed" / "index.html"
    if indexed.is_file():
        pages["indexed"] = indexed.read_text(encoding="utf-8")
    monthly = directory / "joint_technical" / "index.html"
    if monthly.is_file():
        pages["monthly"] = monthly.read_text(encoding="utf-8")
    snapshot = directory / "forecast_screen.json"
    screen = _screen_rows(snapshot, pages.get("forecast", ""))
    if screen:
        payload["screen"] = screen
    elif snapshot.is_file() and "forecast" in pages:
        payload["screenWarning"] = "盤後清單與 K 線資料不完整或批次不符，本頁略過篩選。請重新產生預測報表。"
    payload["pages"] = pages
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    path = directory / "dashboard.html"
    path.write_text(template.replace("__DATA__", data), encoding="utf-8")
    return path
