"""只萃取原文明載事實。"""

from datetime import datetime
from typing import Literal
from pydantic import model_validator, ValidationInfo
from quant_trader.llm.client import Client
from quant_trader.data.events import connect

from pydantic import BaseModel, ConfigDict, Field
from quant_trader.data.news import TAIPEI

VERSION = "facts-v1"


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
            n not in info.context["text"] or not any(c.isdigit() for c in n)
            for n in self.numbers
        ):
            raise ValueError("數字與原文不符")
        return self


def extract(client, event_id, text):
    output, error = client.run(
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


def main():
    import json

    client = Client()
    db = connect()
    for key, text in db.execute(
        "SELECT event_id,fields FROM raw ORDER BY first_seen_at DESC"
    ).fetchall():
        result = extract(client, key, text)
        if result:
            with db:
                db.execute(
                    """INSERT INTO facts VALUES(?,?,?) ON CONFLICT(event_id) DO UPDATE
                  SET extracted_at=excluded.extracted_at,payload=excluded.payload WHERE facts.payload!=excluded.payload""",
                    (key, datetime.now(TAIPEI).isoformat(), json.dumps(result)),
                )
        elif client.offline or not all(client.metadata(VERSION).values()):
            break


if __name__ == "__main__":
    main()
