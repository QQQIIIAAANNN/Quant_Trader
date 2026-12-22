"""只提供複核文件，不改持倉或下單。"""

import json
import logging
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from quant_trader.config import resolve_path
from quant_trader.data import events, fundamentals
from quant_trader.llm import memo
from quant_trader.llm.client import Client
from quant_trader.strategy.event import ZONES

VERSION = "review-v1"
COLUMNS = "symbol sleeve verdict reason_code confidence model prompt_version".split()


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    verdict: Literal["keep", "reduce", "veto"]
    reason_code: Literal["intact", "uncertain", "adverse", "invalidated"]
    confidence: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def consistent(self):
        if (
            self.verdict
            != {
                "intact": "keep",
                "uncertain": "keep",
                "adverse": "reduce",
                "invalidated": "veto",
            }[self.reason_code]
        ):
            raise ValueError("判斷與原因矛盾")
        return self


def judge(client, key, payload):
    try:
        if pd.Timestamp(key["date"]) <= pd.Timestamp(
            client.cfg["cutoff"] or "2100-01-01"
        ):
            raise ValueError("非樣本外")
        answer, error = client.run(
            "review",
            key,
            VERSION,
            "根據理由、失效狀態、基本面與反向事件複核。intact 或 uncertain 用 keep，adverse 用 reduce，invalidated 用 veto。不可加碼",
            payload,
            Verdict,
        )
        if answer:
            return answer
    except Exception as exc:
        error = type(exc).__name__
    logging.warning("複核略過 %s %s", key, error)
    return dict(verdict="keep", reason_code="unavailable", confidence=0.0)


def daily(market, as_of, candidates, holdings, client=None, *, replay=False):
    client = client or Client()
    end = events.local(as_of)
    day = end.tz_convert(ZONES[market]).date().isoformat()
    items = pd.concat([holdings, candidates], ignore_index=True)
    if items.empty:
        items = pd.DataFrame(columns=["symbol", "sleeve"])
    if "as_of" in items:
        items = items[items.as_of.map(lambda t: pd.isna(t) or events.local(t) <= end)]
    items = items.drop_duplicates(["symbol", "sleeve"], keep="last")
    start = end - pd.Timedelta(hours=72)
    if replay:
        with events.connect() as db:
            recent = pd.read_sql_query(
                """SELECT symbol,type,published_at,fields FROM raw JOIN links USING(event_id)
                 WHERE market=? AND source!='Google RSS' AND published_at BETWEEN ? AND ?""",
                db,
                params=[market, start.isoformat(), end.isoformat()],
            )
            recent["published_at"] = pd.to_datetime(
                recent.published_at, format="mixed", utc=True
            ).dt.tz_convert(events.TAIPEI)
    else:
        recent = events.load(market, start, end)
    recent = recent[recent.published_at.between(start, end)]
    facts = fundamentals.load(market, items.symbol.tolist(), end)
    rows = []
    for r in items.to_dict("records"):
        key = dict(market=market, date=day, symbol=r["symbol"], sleeve=r["sleeve"])
        if replay:
            key["replay_at"] = end.isoformat()
        summary = facts[facts.symbol == r["symbol"]].groupby("kind").tail(1)
        links = recent[recent.symbol == r["symbol"]]
        payload = dict(
            thesis=r.get("thesis"),
            invalidation=r.get("invalidation"),
            status=r.get("invalidation_status", "未知"),
            horizon_days=r.get("horizon_days"),
            events=links[["type", "published_at", "fields"]].to_dict("records"),
            fundamentals=json.loads(
                summary.to_json(orient="records", date_format="iso")
            ),
        )
        if any(
            pd.isna(payload[k]) or not str(payload[k]).strip()
            for k in ("thesis", "invalidation", "horizon_days")
        ):
            logging.getLogger(__name__).warning("缺候選理由、失效條件或持有期 %s", key)
            answer = dict(verdict="keep", reason_code="unavailable", confidence=0.0)
        else:
            answer = judge(client, key, payload)
        rows.append(
            dict(
                **key, **answer, **client.metadata(VERSION), **payload, count=len(links)
            )
        )
    output = pd.DataFrame(rows, columns=COLUMNS)
    if replay:
        return output
    path = resolve_path(f"data/review/{market}_{day}.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    output.to_parquet(temp, index=False)
    temp.replace(path)
    memo.write(resolve_path(f"reports/events/{market}_{day}.md"), day, rows)
    return output


def review_files(market, as_of, snapshot=None, client=None, *, replay=False):
    """只讀每日候選與指定的持股快照，不寫入帳戶。"""
    day = events.local(as_of).tz_convert(ZONES[market]).date().isoformat()
    root = resolve_path("data/candidates")
    frames = []
    for sleeve in ("M", "V", "E1", "E2", "E3", "E4"):
        path = root / sleeve / f"{market}_{day}.parquet"
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        if not frame.empty:
            if not (
                frame.sleeve.eq(sleeve)
                & frame.market.eq(market)
                & pd.to_datetime(frame.date).eq(day)
            ).all():
                raise ValueError("候選與檔名不符")
            frame["invalidation_status"] = frame.action.map(
                {"exit": "已失效", "hold": "持有中", "enter": "新候選"}
            )
            frames.append(frame)
    holdings = []
    if snapshot:
        account = json.loads(snapshot.read_text(encoding="utf-8"))
        if not account.get("history") or account["history"][-1]["day"] != day:
            raise ValueError("持股快照與訊號日不符")
        for lot in account["positions"].values():
            holdings.append(
                dict(
                    lot,
                    thesis=lot["reason"],
                    invalidation_status="已失效" if lot.get("deferred") else "持有中",
                )
            )
    if not frames and not holdings:
        return pd.DataFrame(columns=COLUMNS)
    candidates = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return daily(
        market, as_of, candidates, pd.DataFrame(holdings), client, replay=replay
    )


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("market", choices=["TW", "US"])
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--replay-at", help="歷史訊號時間，含時區")
    args = parser.parse_args()
    stamp = args.replay_at or pd.Timestamp.now("UTC")
    result = review_files(
        args.market, stamp, args.snapshot, replay=bool(args.replay_at)
    )
    print(args.market, "複核筆數", len(result))


if __name__ == "__main__":
    main()
