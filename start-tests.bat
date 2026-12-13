@echo off
cd /d "%~dp0"
echo Running Agentic Chaos Crash Test Suite...
if not exist "venv\Scripts\python.exe" (
    echo Virtual environment not found. Please create one using 'python -m venv venv' and install requirements.
    exit /b 1
)
"venv\Scripts\python.exe" -m pytest -q -p no:cacheprovider %*
exit /b %errorlevel%
