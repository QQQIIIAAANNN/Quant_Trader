"""只萃取原文明載事實。"""

import json
import logging
import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from quant_trader.data.events import connect
from quant_trader.data.news import TAIPEI
from quant_trader.llm.client import Client

VERSION = "facts-v2"


class Facts(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    type: Literal["conference", "earnings", "technology", "policy", "other"]
    symbols: list[str]
    direction: Literal["up", "down", "flat", "unknown"]
    guidance: Literal["raised", "lowered", "unchanged", "unknown"]
    numbers: list[str]
    confidence: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def verify(self, info: ValidationInfo):
        if any(
            not any(c.isdigit() for c in n)
            or not re.search(
                r"(?<![0-9.,])" + re.escape(n) + r"(?![0-9]|[.,][0-9])",
                info.context["text"],
            )
            for n in self.numbers
        ):
            raise ValueError("數字與原文不符")
        return self


def extract(client, event_id, text):
    output, _ = client.run(
        "extract",
        event_id,
        VERSION,
        "只摘錄文內明示的數字原字串、代號、方向與指引，不推測影響，不明用 unknown 或空陣列",
        dict(text=text),
        Facts,
    )
    if output:
        return dict(output, **client.metadata(VERSION))
    return None


def pending(db, meta):
    """增量只讀訓練截止日之後、尚未以同模型與提示完成的原文；截止日前的結果不能驗證，不浪費推論。"""
    return db.execute(
        """SELECT event_id,fields FROM raw LEFT JOIN facts USING(event_id)
        WHERE published_at > ? AND (payload IS NULL OR json_extract(payload,'$.model') IS NOT ?
        OR json_extract(payload,'$.version') IS NOT ?
        OR json_extract(payload,'$.quantization') IS NOT ?
        OR json_extract(payload,'$.cutoff') IS NOT ?
        OR json_extract(payload,'$.prompt_version') IS NOT ?)
        ORDER BY published_at DESC""",
        [f"{meta['cutoff']}T23:59:59.999999+08:00"]
        + [
            meta[k]
            for k in ("model", "version", "quantization", "cutoff", "prompt_version")
        ],
    ).fetchall()


def main():
    client = Client()
    meta = client.metadata(VERSION)
    if not all(meta.values()):
        logging.getLogger(__name__).warning("本機模型設定不完整，略過萃取")
        return
    db = connect()
    for key, text in pending(db, meta):
        fields = json.loads(text)
        for name in ("url", "accession"):
            fields.pop(name, None)
        result = extract(client, key, json.dumps(fields, ensure_ascii=False))
        if result:
            with db:
                db.execute(
                    """INSERT INTO facts VALUES(?,?,?) ON CONFLICT(event_id) DO UPDATE
                  SET extracted_at=excluded.extracted_at,payload=excluded.payload WHERE facts.payload!=excluded.payload""",
                    (key, datetime.now(TAIPEI).isoformat(), json.dumps(result)),
                )
        elif client.offline:
            break


if __name__ == "__main__":
    main()
