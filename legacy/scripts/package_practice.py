"""打包本機虛擬盤。白名單只含公開快照、歷史研究和程式，不複製帳戶、快取或憑證。"""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from zoneinfo import TZPATH

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "src/quant_trader"
WEB = APP / "backtest"


def ny_zone():
    for folder in TZPATH:
        path = Path(folder) / "America/New_York"
        if path.is_file():
            return path.read_bytes()
    from importlib.resources import files
    return files("tzdata.zoneinfo.America").joinpath("New_York").read_bytes()


def main():
    target = ROOT / "reports/Quant_Trader_Practice.zip"
    with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=4) as z:
        for name in ("live.html", "practice.html", "swing.html", "server.py", "practice.py",
                     "intraday.py", "watch.py", "quotes.py"):
            z.write(WEB / name, name)
        z.writestr("New_York.tzif", ny_zone())
        for name in ("dashboard.sqlite", "swing.sqlite"):
            z.write(ROOT / "data" / name, name)
        for name in ("live.md", "practice.md", "swing.md"):
            z.write(ROOT / "docs" / name, name)
        if (ROOT / "reports/dashboard.html").exists():
            z.write(ROOT / "reports/dashboard.html", "research.html")
        for name in ("data/brief_TW.json", "data/brief_US.json", "config/monitor.yaml",
                     "config/universe.yaml", "config/indexed.yaml"):
            z.write(ROOT / name, name)
        for name in ("__init__", "config", "models", "monitor/__init__", "monitor/events",
                     "monitor/run", "monitor/language", "monitor/turnover", "signals/__init__",
                     "signals/prices", "backtest/__init__", "backtest/intraday", "backtest/quotes",
                     "execution/__init__", "execution/briefing"):
            z.write(APP / (name + ".py"), "src/quant_trader/" + name + ".py")
        z.writestr("requirements.txt", """pandas>=2.2
PyYAML>=6
requests>=2.31
urllib3>=1.26
yfinance>=0.2.40
exchange-calendars>=4.13,<5
pydantic>=2
anthropic>=2.19
tzdata
""")
        for name, command in [("start", "server.py"), ("refresh", "-m quant_trader.execution.briefing"),
                              ("schedule", "-m quant_trader.execution.briefing --schedule")]:
            z.writestr(name + ".bat", fr'''@echo off
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src"
where py >nul 2>nul
if errorlevel 1 (
    python {command} %*
) else (
    py -3 {command} %*
)
pause
'''.replace("\n", "\r\n"))
        z.writestr("請先閱讀.txt", """解壓後執行 start.bat 或 python server.py，開啟 http://127.0.0.1:3000/practice 。
需要 Python 3.11 以上。預設沒有啟動策略。台美股要分開啟動。關閉瀏覽器後伺服器仍可模擬成交。
更新資料前先執行 py -3 -m pip install -r requirements.txt，再執行 refresh.bat 或 schedule.bat。
虛擬資金與成交只存在這台電腦的 practice.sqlite。更多資訊見 practice.md。
""".encode("utf-8-sig"))
    with ZipFile(target) as z:
        assert z.testzip() is None
    print(target)


if __name__ == "__main__":
    main()
