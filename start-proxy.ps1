Set-Location $PSScriptRoot
# .venv has every package of requirements.lock; the old venv\ only those of the October proxy
$py = ".venv\Scripts\python.exe"
if (!(Test-Path $py)) { $py = "venv\Scripts\python.exe" }
if (!(Test-Path $py)) {
    Write-Host "No Python environment found. Create one with: python -m venv .venv; .venv\Scripts\python -m pip install -r requirements.lock" -ForegroundColor Red
    exit 1
}
Write-Host "Starting Agentic Chaos Crash Test Proxy (http://127.0.0.1:8080)..." -ForegroundColor Green
& $py -m acct proxy --reload @args
