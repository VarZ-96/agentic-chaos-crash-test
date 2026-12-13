@echo off
cd /d "%~dp0"
rem .venv has every package of requirements.lock; the old venv\ only those of the October proxy
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=venv\Scripts\python.exe"
if not exist "%PY%" (
    echo No Python environment found. Create one with:
    echo     python -m venv .venv
    echo     .venv\Scripts\python -m pip install -r requirements.lock
    exit /b 1
)
echo Recomputing Hypotheses and Security Tables from data\results.db...
"%PY%" -m acct analysis %*
exit /b %errorlevel%
