@echo off
setlocal
cd /d "%~dp0.."
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
".venv\Scripts\python.exe" -m quant_trader.data.events >> logs\events.log 2>&1
set "result=%errorlevel%"
".venv\Scripts\python.exe" -m research.events.forward --month-end >> logs\events.log 2>&1
if errorlevel 1 set "result=1"
exit /b %result%
