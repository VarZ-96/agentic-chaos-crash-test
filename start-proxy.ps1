Set-Location $PSScriptRoot
Write-Host "Starting Agentic Chaos Crash Test Proxy (http://127.0.0.1:8080)..." -ForegroundColor Green
if (!(Test-Path "venv\Scripts\python.exe")) {
    Write-Host "Virtual environment not found. Please create one using 'python -m venv venv' and install requirements." -ForegroundColor Red
    exit 1
}
& .\venv\Scripts\python.exe -m uvicorn main:app --port 8080 --reload @args
