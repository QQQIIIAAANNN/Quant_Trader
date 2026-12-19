@echo off
cd /d "%~dp0.."
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
.venv\Scripts\python.exe -m quant_trader.cli monitor --news-only >> logs\monitor.log 2>&1
