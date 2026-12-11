@echo off
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-gcs.ps1" -Simulate -PowerProfile max
pause
