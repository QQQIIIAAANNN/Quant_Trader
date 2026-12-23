"""獨立觀察資料，不供策略或模擬盤讀取。"""
from datetime import datetime
from zoneinfo import ZoneInfo

TAIPEI = ZoneInfo("Asia/Taipei")


def roc_date(value):
    text = str(value)
    if len(text) != 7 or not text.isdigit():
        raise ValueError(f"民國日期格式錯誤 {text}")
    return datetime.strptime(str(int(text[:3]) + 1911) + text[3:], "%Y%m%d").date()
