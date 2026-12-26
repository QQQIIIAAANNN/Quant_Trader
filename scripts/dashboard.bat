@echo off
setlocal
cd /d "%~dp0.."
set "PYTHONPATH=%CD%\src"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv || goto :error
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "from quant_trader.dashboard import server" 2>nul
if errorlevel 1 (
    "%PY%" -m pip install -r scripts\viewer-requirements.txt || goto :error
)
"%PY%" -m quant_trader.dashboard --open %*
if errorlevel 1 goto :error
exit /b 0

:error
echo Could not start dashboard. Requires Python 3.11 or newer.
pause
exit /b 1
