@echo off
cd /d "%~dp0.."
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
echo ===== %date% %time% ===== >> logs\daily.log
".venv\Scripts\python.exe" -m quant_trader.execution.paper_core >> logs\daily.log 2>&1
exit /b %errorlevel%
