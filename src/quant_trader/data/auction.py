"""台股盤前現股報價的原始觀測，不推論成交價，也不輸入模型。"""

import argparse
import json
import re
from datetime import date, datetime, time, timedelta
from time import sleep
from zoneinfo import ZoneInfo

import requests

from quant_trader.config import resolve_path
from quant_trader.data.sessions import schedule

URL = "https://mis.twse.com.tw/stock/api/getStockInfo.jsp"
ZONE = ZoneInfo("Asia/Taipei")
START, END = time(8, 30), time(9)
STEP = timedelta(seconds=30)


def clock():
    return datetime.now(ZONE)


def channels(symbols):
    result = {}
    for symbol in symbols:
        if not re.fullmatch(r"\d{4,6}\.TWO?", symbol):
            raise ValueError(f"請使用台股代號，例如 2330.TW 或 8299.TWO，收到 {symbol}")
        code, ext = symbol.split(".")
        result[f"{'tse' if ext == 'TW' else 'otc'}_{code}.tw"] = symbol
    if not 1 <= len(result) <= 20:
        raise ValueError("一次請指定 1 至 20 檔")
    return result


def fetch(names):
    params = dict(ex_ch="|".join(names), json=1, delay=0, _=int(clock().timestamp() * 1000))
    response = requests.get(URL, params=params, timeout=8, allow_redirects=False)
    response.raise_for_status()
    if response.status_code != 200 or not response.content.lstrip().startswith(b"{"):
        raise ValueError(f"證交所未提供 JSON（HTTP {response.status_code}），停止擷取")
    data = response.json()
    if not isinstance(data.get("msgArray"), list):
        raise ValueError("證交所回應缺少 msgArray，停止擷取")
    return data["msgArray"]


def observations(names, rows, received):
    """保留交易所原欄名。日期、時間可核對才標示為當日盤前，欄位意義仍待實測。"""
    result = {symbol: {"status": "missing"} for symbol in names.values()}
    for raw in rows:
        channel = f"{raw.get('ex')}_{raw.get('ch')}"
        if channel not in names:
            continue
        status = "unverified_time"
        try:
            stamp = datetime.strptime(f"{raw.get('d')} {raw.get('t')}", "%Y%m%d %H:%M:%S").replace(tzinfo=ZONE)
            if stamp.date() == received.date() and START <= stamp.time() < END and stamp <= received:
                status = "preopen_time"
            else:
                status = "outside_window"
        except ValueError:
            pass
        result[names[channel]] = dict(status=status, raw=raw)
    return result


def record(names, day, folder):
    if str(day) not in schedule("TW").index:
        raise ValueError(f"{day} 台股休市或不在日曆中")
    begin, end = (datetime.combine(day, t, ZONE) for t in (START, END))
    if clock() >= end:
        raise ValueError("已過目標日開盤時間，無法補錄盤前報價")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{day}.jsonl"
    print(f"台北時間 {begin} 起每 30 秒記錄，輸出 {path}", flush=True)
    tick = begin
    while tick < end:
        sleep(max(0, (tick - clock()).total_seconds()))
        requested = clock()
        if requested >= end:
            break
        item = dict(requested=requested.isoformat(), symbols=list(names.values()))
        stop = False
        try:
            rows = fetch(names)
            received = clock()
            if received >= end:
                item["error"] = "回應已過開盤，不採計"
            else:
                item["observations"] = observations(names, rows, received)
        except (requests.RequestException, ValueError) as error:
            received = clock()
            item["error"] = str(error)
            stop = isinstance(error, (requests.HTTPError, ValueError))
        item["received"] = received.isoformat()
        with path.open("a", encoding="utf-8") as file:
            print(json.dumps(item, ensure_ascii=False), file=file)
        print(
            received.isoformat(),
            item.get("error") or {k: v["status"] for k, v in item["observations"].items()},
            flush=True,
        )
        if stop:
            raise ValueError("來源拒絕或資料格式不符，請先用 --probe 確認")
        # 晚啟動或從睡眠恢復時跳過已經錯過的時段。
        tick = begin + ((received - begin) // STEP + 1) * STEP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("symbols", nargs="+")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--date", type=date.fromisoformat, help="要記錄的台北交易日，YYYY-MM-DD")
    mode.add_argument("--probe", action="store_true", help="只檢查一次連線、代號與欄位，不寫入")
    args = parser.parse_args()
    try:
        names = channels(args.symbols)
        if args.probe:
            rows = observations(names, fetch(names), clock())
            for symbol, item in rows.items():
                print(symbol, item["status"], sorted(item.get("raw", {})))
            if any("raw" not in item for item in rows.values()):
                raise ValueError("有代號未收到行情")
        else:
            record(names, args.date, resolve_path("data/auction"))
    except (ValueError, requests.RequestException) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
