@echo off
REM AI-Detect backend (Member 4) with the same settings as the Dockerfile and CI:
REM v4 audio model, repository root on PYTHONPATH. Keep this window open while you use the extension.
set "ROOT=%~dp0.."
cd /d "%ROOT%\backend"
set AI_AUDIO_VERSION=v4
set "PYTHONPATH=%ROOT%;%ROOT%\backend"
set "PY=%ROOT%\backend\venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
echo Starting the AI-Detect backend... wait for "Application startup complete".
echo (First start downloads the wav2vec2 model, about 360 MB.)
"%PY%" -m uvicorn app.main:app --port 8000
pause
