"""連線檢查：列出端點上的模型，送一則小題目，確認能回傳 JSON。不寫入任何資料庫。

    python -m quant_trader.llm.check
"""
import json
import time

import requests

from quant_trader.llm.client import headers, load_config

QUESTION = "台積電公告 11 月營收年增 35%，創單月新高。"
INSTRUCTION = '只傳回 JSON：{"event_type": "monthly_revenue|earnings|dividend|policy|other", "direction": 1|0|-1, "number": 數字或null}'


def get(session, cfg, path):
    r = session.get(cfg["base_url"].rstrip("/") + path, headers=headers(cfg), timeout=cfg["timeout"])
    r.raise_for_status()
    return r.json()


def ask(session, cfg, model):
    body = dict(model=model, temperature=0, response_format={"type": "json_object"},
                messages=[dict(role="system", content=INSTRUCTION), dict(role="user", content=QUESTION)])
    start = time.monotonic()
    r = session.post(cfg["base_url"].rstrip("/") + "/chat/completions", json=body,
                     headers=headers(cfg), timeout=cfg["timeout"], allow_redirects=False)
    r.raise_for_status()
    choice = r.json()["choices"][0]
    return choice["message"]["content"], choice.get("finish_reason"), time.monotonic() - start


def main():
    cfg = load_config()
    print("端點", cfg["base_url"])
    with requests.Session() as session:
        session.trust_env = False
        models = [m["id"] for m in get(session, cfg, "/models").get("data", [])]
        print("可用模型", models)
        model = cfg.get("model") or (models[0] if models else "")
        content, finish, seconds = ask(session, cfg, model)
        print(f"模型 {model}　耗時 {seconds:.1f} 秒　結束原因 {finish}")
        print("回覆", content)
        print("JSON 解析", "成功" if isinstance(json.loads(content), dict) else "失敗")
    missing = [k for k in ("model", "version", "quantization", "cutoff") if not cfg.get(k)]
    if missing:
        print("尚未填寫，正式萃取會略過：", "、".join(missing))


if __name__ == "__main__":
    main()
