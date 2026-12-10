@echo off
REM Stop starting the AI-Detect backend automatically.
powershell -NoProfile -Command "$lnk = Join-Path ([Environment]::GetFolderPath('Startup')) 'AI-Detect backend.lnk'; if (Test-Path $lnk) { Remove-Item $lnk; Write-Host 'Autostart removed.' -ForegroundColor Green } else { Write-Host 'Autostart was not on.' }"
pause
