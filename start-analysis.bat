@echo off
cd /d "%~dp0"
echo Recomputing Hypotheses and Security Tables from data\results.db...
if not exist "venv\Scripts\python.exe" (
    echo Virtual environment not found. Please create one using 'python -m venv venv' and install requirements.
    exit /b 1
)
if not exist "data\results.db" (
    echo data\results.db not found. Unpack results\results.zip into data\ first.
    exit /b 1
)
"venv\Scripts\python.exe" -m study.hypotheses %*
if errorlevel 1 exit /b %errorlevel%
echo.
"venv\Scripts\python.exe" -m study.security %*
exit /b %errorlevel%
