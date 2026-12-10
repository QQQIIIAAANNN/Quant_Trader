@echo off
rem First-time setup: create .venv, install the package, run tests.
cd /d "%~dp0.."
python -m venv .venv || goto :error
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -e ".[dev]" || goto :error
pytest -q || goto :error
echo Setup complete.
exit /b 0

:error
echo Setup failed.
exit /b 1
