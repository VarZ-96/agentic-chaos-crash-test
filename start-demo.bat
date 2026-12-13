@echo off
cd /d "%~dp0"
echo Running Imran's Double-Order Terminal Demo...
if not exist "venv\Scripts\python.exe" (
    echo Virtual environment not found. Please create one using 'python -m venv venv' and install requirements.
    exit /b 1
)
"venv\Scripts\python.exe" -m study.demo %*
exit /b %errorlevel%
