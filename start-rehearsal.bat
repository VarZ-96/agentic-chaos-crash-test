@echo off
cd /d "%~dp0"
echo Running Full Scripted Crash-Test Rehearsal (writes to data\rehearsal\)...
if not exist "venv\Scripts\python.exe" (
    echo Virtual environment not found. Please create one using 'python -m venv venv' and install requirements.
    exit /b 1
)
"venv\Scripts\python.exe" scripts\rehearse.py %*
exit /b %errorlevel%
