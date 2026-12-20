"""Kronos-base 的到期核對和價位區間校準。與選股、部位大小完全分離。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_trader.config import resolve_path
from quant_trader.signals.prices import above
from research.kronos.chart import ROOT, Z90
from research.kronos.ledger import settle

CUT = pd.Timestamp("2026-03-31")
MIN_DATES = 5
KEYS = ["market", "horizon"]


def calibrate(history):
    """每市場、每期間估一個擴張倍數，跨越分界的預測兩邊都不用。"""
    if (history.target <= history.as_of).any() or history.duplicated(["symbol", "as_of", "horizon"]).any():
        raise ValueError("預測日期倒置或重複")
    if not np.isfinite(history.sigma).all() or (history.sigma <= 0).any():
        raise ValueError("歷史波動率無效")
    train = history.loc[history.target <= CUT].copy()
    train["miss"] = np.maximum.reduce([
        np.log(train.p10 / train.actual), np.log(train.actual / train.p90), np.zeros(len(train))
    ]) / train.sigma
    fits = train.groupby(KEYS).agg(
        fit_dates=("as_of", "nunique"), fit_n=("symbol", "size"),
        scale=("miss", lambda s: s.quantile(.80, interpolation="higher")),
    ).reset_index()
    fits.loc[fits.fit_dates < MIN_DATES, "scale"] = np.nan
    test = history.loc[history.as_of > CUT].merge(fits, how="left", on=KEYS, validate="many_to_one")
    test["adjusted_low"] = test.p10 * np.exp(-test.scale * test.sigma)
    test["adjusted_high"] = test.p90 * np.exp(test.scale * test.sigma)
    test["hv_low"] = test["last"] * np.exp(-Z90 * test.sigma)
    test["hv_high"] = test["last"] * np.exp(Z90 * test.sigma)
    return test, fits


def interval(actual, last, low, high):
    """中央 80% 的區間分數，寬度與落在區間外的距離均受罰。"""
    outside = (low - actual).clip(lower=0) + (actual - high).clip(lower=0)
    covered = ~(above(low, actual) | above(actual, high))
    return dict(coverage=covered.mean(), width=((high-low)/last).mean(),
                score=(((high-low) + 10*outside)/last).mean())


def evaluate(batch):
    last, actual = batch["last"], batch.actual
    up = above(actual, last)
    observed = up.astype(int) - above(last, actual).astype(int)
    predicted = above(batch["median"], last).astype(int) - above(last, batch["median"]).astype(int)
    probability = batch.up / batch.samples
    strong = probability >= .70
    result = dict(
        dates=batch.as_of.nunique(), n=len(batch), symbols=batch.symbol.nunique(),
        first=str(batch.as_of.min().date()), end=str(batch.target.max().date()),
        hits=int((observed == predicted).sum()), rising=int(up.sum()),
        mae=((batch["median"] - actual).abs()/last).mean(), flat_mae=((last-actual).abs()/last).mean(),
        brier=((probability - up.astype(float))**2).mean(),
        strong_n=int(strong.sum()), strong_dates=batch.as_of[strong].nunique(),
        strong_up=int(up[strong].sum()), strong_prob=probability[strong].mean(),
    )
    if "joint_up" in batch:
        valid = batch.joint_up.between(0, 1)
        if valid.any():
            predicted_up = batch.loc[valid, "joint_up"]
            target = up.loc[valid].astype(float)
            result["joint_n"] = len(target)
            result["joint_hit"] = ((predicted_up >= .5) == target).mean()
            result["joint_brier"] = ((predicted_up - target) ** 2).mean()
    if {"index_up", "stock_up"}.issubset(batch):
        valid = batch.index_up.between(0, 1) & batch.stock_up.between(0, 1)
        if valid.any():
            target = up.loc[valid].astype(float)
            result["paired_n"] = len(target)
            for name in ("index_up", "stock_up"):
                pred = batch.loc[valid, name]
                result[name + "_hit"] = ((pred >= .5) == target).mean()
                result[name + "_brier"] = ((pred - target) ** 2).mean()
    for name, low, high in (("raw", "p10", "p90"), ("adjusted", "adjusted_low", "adjusted_high"),
                            ("hv", "hv_low", "hv_high")):
        if low in batch and batch[low].notna().all() and batch[high].notna().all():
            scores = interval(actual, last, batch[low], batch[high])
            result.update({f"{name}_{k}": v for k, v in scores.items()})
    return result


def summary(table, source, *, by_date=False):
    if table.empty:
        return []
    keys = KEYS + (["as_of"] if by_date else [])
    return [dict(source=source, **dict(zip(keys, key)), **evaluate(batch))
            for key, batch in table.groupby(keys)]


def refresh(directory, root=ROOT, now=None, *, link_to_chart=False):
    """預測頁每次產生後更新。沒有歷史回放資料時仍可獨立核對前瞻。"""
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    out = directory / "validation"
    out.mkdir(parents=True, exist_ok=True)
    ledger = settle(root, now)
    results, dates = [], []
    counts = []
    if not ledger.empty:
        ledger.to_csv(out / "ledger.csv", index=False)
        for (market, horizon), batch in ledger.groupby(KEYS):
            pending = batch.loc[batch.status == "pending", "target"]
            counts.append(dict(market=market, horizon=int(horizon), **batch.status.value_counts().to_dict(),
                               next=str(pending.min().date()) if len(pending) else None))
        done = ledger[ledger.status == "settled"]
        results += summary(done, "forward")
        dates += summary(done, "forward", by_date=True)
    history_path = out / "history.csv"
    fits = failures = pd.DataFrame()
    if history_path.is_file():
        history = pd.read_csv(history_path, parse_dates=["as_of", "target"])
        failed = history.loc[~history.valid]
        failures = failed.assign(stage=np.select(
            [failed.target <= CUT, failed.as_of > CUT], ["fit", "holdout"], default="gap"
        )).groupby(KEYS + ["stage"]).size().reset_index(name="n")
        test, fits = calibrate(history.loc[history.valid])
        fits.to_csv(out / "calibration.csv", index=False)
        test.to_csv(out / "holdout.csv", index=False)
        results += summary(test, "holdout")
        dates += summary(test, "holdout", by_date=True)
    columns = ["source", *KEYS, "dates", "n", "hits", "rising"]
    scores = pd.DataFrame(results) if results else pd.DataFrame(columns=columns)
    per_date = pd.DataFrame(dates) if dates else pd.DataFrame(columns=[*columns, "as_of"])
    scores.to_csv(out / "scores.csv", index=False)
    per_date.to_csv(out / "dates.csv", index=False)

    def records(frame):
        return json.loads(frame.to_json(orient="records", date_format="iso"))

    payload = dict(counts=counts, scores=records(scores), dates=records(per_date),
                   fits=records(fits), failures=records(failures), cut=str(CUT.date()),
                   generated=str(now.tz_convert("Asia/Taipei").date()))
    data = json.dumps(payload, allow_nan=False, ensure_ascii=False).replace("<", r"\u003c")
    template = Path(__file__).with_name("accuracy.html").read_text(encoding="utf-8")
    link = '<a href="forecast.html">K 線預測 ↗</a>' if link_to_chart or (directory / "forecast.html").is_file() else ""
    path = directory / "accuracy.html"
    path.write_text(template.replace("<!--chart-->", link).replace("__DATA__", data), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(refresh(resolve_path("reports")))
