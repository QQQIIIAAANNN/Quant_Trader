"""獨立的盤中技術觀察。時間一律是 Unix 秒，分 K 以起點標記，收完才可使用。"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

try:
    NEW_YORK = ZoneInfo("America/New_York")
except ZoneInfoNotFoundError:  # Windows 獨立包附帶 IANA 時區檔
    with Path(__file__).with_name("New_York.tzif").open("rb") as f:
        NEW_YORK = ZoneInfo.from_file(f)

TAIPEI = timezone(timedelta(hours=8))
WINDOW = 15
LIMIT = {"regular": .03, "pre": .05, "post": .05, "night": .05}
FRESH = 120


def session(stamp, tw=False, periods=None):
    """回傳所屬交易日與時段。時段僅供分組，不能證明開市或有成交。"""
    local = datetime.fromtimestamp(stamp, TAIPEI if tw else NEW_YORK)
    day = local.date()
    minute = local.hour * 60 + local.minute
    if not tw and minute >= 1200:
        day += timedelta(days=1)
    key = day.isoformat()
    if day.weekday() >= 5:
        return key, "closed"
    if periods and "regular" in periods:
        start = periods["regular"][0]
        if datetime.fromtimestamp(start, TAIPEI if tw else NEW_YORK).date() == day:
            for name, (a, b) in periods.items():
                if a <= stamp < b:
                    return key, name
            if tw or 240 <= minute < 1200:
                return key, "closed"
    if tw:
        return key, "regular" if 540 <= minute < 810 else "closed"
    if minute < 240 or minute >= 1200:
        return key, "night"
    if minute < 570:
        return key, "pre"
    return key, "regular" if minute < 960 else "post"


def volume_ratio(window):
    """最近 5 分鐘均量 / 更早 10 分鐘量中位數，零量或缺值不判定。"""
    volumes = [bar[2] for bar in window[-WINDOW:]]
    if not all(volumes):
        return None
    return sum(volumes[-5:]) / 5 / median(volumes[:-5])


def scan(bars, tw, periods):
    events, seen = [], {}
    window = []
    group = latest = None
    for t, price, volume in bars:
        bucket = session(t, tw, periods)
        if bucket != group or window and t != window[-1][0] + 60:
            window = []
            group = bucket
        day, phase = bucket
        latest = None
        if phase not in LIMIT:
            continue
        window.append((t, price, volume))
        if len(window) < WINDOW + 3:
            continue
        window = window[-(WINDOW + 3):]
        base = median(b[1] for b in window[:3])
        changes = [round(bar[1] / base - 1, 10) for bar in window[-3:]]
        limit = LIMIT[phase]
        side = "down" if max(changes) <= -limit else "up" if min(changes) >= limit else None
        latest = dict(day=day, phase=phase, end=t + 60, price=price, base=base, change=changes[-1],
                      ratio=volume_ratio(window), limit=limit, side=side)
        key = day, phase, side
        if side and (key not in seen or t - seen[key] >= 1800):
            events.append(latest)
            seen[key] = t
    return latest, events


def observation(quote, now):
    """舊資料僅供回看。不能以取得時間替代行情時間，也不把已過期快取當新訊號。"""
    tw = quote["ticker"].endswith((".TW", ".TWO"))
    periods = quote.get("periods")
    current = session(now, tw, periods)
    cutoff = min(now, quote["fetched"])
    bars = [bar for bar in quote.get("bars", []) if bar[0] + 60 <= cutoff]
    latest, events = scan(bars, tw, periods)
    close = quote.get("close_review")
    phase = "regular" if "periods" in quote and not quote.get("minute") else session(quote["time"], tw, periods)[1]
    if close and periods and "regular" in periods:
        day = session(periods["regular"][0], tw, periods)[0]
        for event in events:
            if event["day"] == day and event["phase"] != "post" and event["end"] <= close["time"] <= cutoff:
                change = round(close["price"] / event["base"] - 1, 10)
                event["close_change"] = change
                event["held"] = change <= -event["limit"] if event["side"] == "down" else change >= event["limit"]
    if quote["failed"] or not 0 <= now - quote["fetched"] < FRESH:
        status = "offline"
    elif "bars" not in quote:
        status = "snapshot"
    elif current[1] == "closed":
        status = "closed"
    elif not bars or session(bars[-1][0], tw, periods) != current:
        status = "unavailable"
    elif not 0 <= now - (bars[-1][0] + 60) < FRESH:
        status = "delayed"
    elif not latest:
        status = "short"
    else:
        status = "recent"
    return dict(status=status, day=current[0], phase=current[1], quote_phase=phase,
                latest=latest, events=events, window=WINDOW, limits=LIMIT)
