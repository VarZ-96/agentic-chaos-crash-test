@echo off
cd /d "%~dp0"
echo Starting Agentic Chaos Crash Test Dashboard (http://127.0.0.1:8765)...
if not exist "venv\Scripts\python.exe" (
    echo Virtual environment not found. Please create one using 'python -m venv venv' and install requirements.
    exit /b 1
)
"venv\Scripts\python.exe" -m dashboard %*
