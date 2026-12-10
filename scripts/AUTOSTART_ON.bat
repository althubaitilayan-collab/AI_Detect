@echo off
REM Start the AI-Detect backend automatically (minimized) every time you sign in to Windows.
powershell -NoProfile -ExecutionPolicy Bypass -Command "$bat = '%~dp0start_backend.bat'; $lnk = Join-Path ([Environment]::GetFolderPath('Startup')) 'AI-Detect backend.lnk'; $s = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk); $s.TargetPath = $bat; $s.WorkingDirectory = (Split-Path $bat); $s.WindowStyle = 7; $s.Save(); Write-Host 'Done: the backend starts (minimized) every time you sign in to Windows.' -ForegroundColor Green"
pause
