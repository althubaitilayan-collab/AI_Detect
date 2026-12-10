@echo off
REM One-time setup of the AI-Detect backend on this Windows computer (double-click).
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_backend.ps1"
echo.
echo Setup finished with code %errorlevel%.
pause
