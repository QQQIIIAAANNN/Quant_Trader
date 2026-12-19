@echo off
rem Daily run after both markets close (e.g. 06:30 Taipei time, Tue-Sat).
rem Collects news, then advances the paper accounts. Output goes to logs\daily.log.
cd /d "%~dp0.."
call .venv\Scripts\activate.bat
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
for %%P in (etf stocks) do (
    echo ===== %date% %time% %%P ===== >> logs\daily.log
    python -m quant_trader.cli --profile %%P news >> logs\daily.log 2>&1
    python -m quant_trader.cli --profile %%P paper >> logs\daily.log 2>&1
)
rem Research only. Run once, after both paper accounts.
python -m quant_trader.cli monitor >> logs\daily.log 2>&1
