"""可攜式預測。只交換數值，閱讀端不需載入權重或執行模型程式。"""

import hashlib
import json
import math
import re
from datetime import UTC, date, datetime

import numpy as np

from quant_trader.config import FORECAST, resolve_path

DAYS = (1, 2, 3, 4, 5, 20)
TRENDS = (1, 5, 20)
PRICE = ("open", "high", "low", "close")
NAME = re.compile(r"[A-Za-z0-9^][A-Za-z0-9._^-]{0,63}")
MAX_BYTES = 64 * 1024


def model_path(run):
    if run not in FORECAST["runs"] or FORECAST["runs"][run]["arm"] == "generative":
        raise ValueError("請選擇支援日 K 和趨勢的模型版本")
    return resolve_path(f"reports/forecast/{run}/live/model.pt")


def revision(run):
    with model_path(run).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()[:16]


def price_rows(info, quantiles, targets, taus):
    """和終端機表格共用同一個價格換算，保留原始精度。"""
    rows = {}
    for (days, field), q in zip(targets, quantiles, strict=True):
        price = info["close"] * np.exp(q * info["vol"] * days**0.5)
        row = rows.setdefault(days, dict(days=days))
        row[field] = float(price[taus.index(0.5)])
        if field == "close":
            row.update(p10=float(price[taus.index(0.1)]), p90=float(price[taus.index(0.9)]))
    return rows


def make_snapshot(info, rows, chance, run, version):
    for days, (up, beat) in zip(FORECAST["horizons"], chance.reshape(2, -1).T, strict=True):
        rows[days].update(up=float(up), beat=float(beat))
    return dict(
        schema=1,
        symbol=info["symbol"],
        model=run,
        revision=version,
        as_of=info["day"].date().isoformat(),
        close=float(info["close"]),
        created_at=datetime.now(UTC).isoformat(),
        waiting=info["waiting"],
        quotes={k: float(np.expm1(v)) for k, v in info["quotes"].items()},
        targets=list(rows.values()),
    )


def _check(test, label):
    if not test:
        raise ValueError(f"預測檔格式有誤，請檢查 {label}")


def _number(n):
    return type(n) in (float, int) and -1e12 < n < 1e12 and math.isfinite(n)


def _name(s):
    return isinstance(s, str) and NAME.fullmatch(s)


def validate(doc):
    """限定 v1，拒絕不完整的 K 棒、無時區時間與非有限數值，不修補模型輸出。"""
    keys = {"schema", "symbol", "model", "revision", "as_of", "close", "created_at", "waiting", "quotes", "targets"}
    _check(type(doc) is dict and doc.keys() == keys and type(doc["schema"]) is int and doc["schema"] == 1, "schema 1")
    for key in ("symbol", "model", "revision"):
        _check(_name(doc[key]), key)
    _check(isinstance(doc["as_of"], str) and date.fromisoformat(doc["as_of"]).isoformat() == doc["as_of"], "as_of")
    _check(isinstance(doc["created_at"], str) and datetime.fromisoformat(doc["created_at"]).tzinfo, "created_at")
    _check(_number(doc["close"]) and doc["close"] > 0, "close")
    _check(type(doc["waiting"]) is list and all(_name(n) for n in doc["waiting"]), "waiting")
    _check(
        type(doc["quotes"]) is dict and all(_name(n) and _number(v) and v > -1 for n, v in doc["quotes"].items()),
        "quotes",
    )
    _check(type(doc["targets"]) is list and len(doc["targets"]) == len(DAYS), "targets")
    for days, row in zip(DAYS, doc["targets"]):
        prices = PRICE if days <= 5 else ("close",)
        required = {"days", "p10", "p90", *prices}
        if days in TRENDS:
            required |= {"up", "beat"}
        _check(
            type(row) is dict and row.keys() == required and type(row["days"]) is int and row["days"] == days,
            f"第 {days} 日欄位",
        )
        _check(all(_number(row[k]) and row[k] > 0 for k in (*prices, "p10", "p90")), "價格")
        _check(row["p10"] <= row["close"] <= row["p90"], "收盤分位數")
        if days <= 5:
            _check(all(row["low"] <= row[k] <= row["high"] for k in ("open", "close")), "K 線高低價")
        if days in TRENDS:
            _check(_number(row["up"]) and 0 <= row["up"] <= 1, "上漲機率")
            beat = row["beat"]
            _check(beat is None or (_number(beat) and 0 <= beat <= 1), "勝過同市場機率")
    return doc


def encode(doc):
    content = json.dumps(validate(doc), sort_keys=True, allow_nan=False)
    _check(len(content) <= MAX_BYTES, "檔案大小")
    return content
