@echo off
rem Agentic Chaos Crash Test - local model qualification. Double-click this file.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_local.ps1" %*
echo.
pause
